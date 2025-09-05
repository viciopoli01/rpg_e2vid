import pandas as pd
import zipfile
from os.path import splitext
import numpy as np
from .timers import Timer
import torch
from pathlib import Path
import cv2
from image_reconstructor import ImageReconstructor
from model.model import E2VIDRecurrent
from torch.utils.data import IterableDataset, DataLoader
import subprocess
from torch.utils.data import get_worker_info

import pandas as pd

class ReconstructorOptions:
    """Options class for ImageReconstructor initialization"""
    def __init__(self):
        # Core reconstruction options
        self.use_gpu = True
        self.no_recurrent = False  # Set to True to disable recurrent connections
        self.color = False  # Set to True for color reconstruction (DAVIS346color only)
        self.auto_hdr = False  # Auto HDR (disabled for color reconstruction)
        
        # Event preprocessing options
        self.hot_pixels_file = None
        self.num_bins_to_show = -1
        self.normalize = True
        self.normalize_median = False
        self.normalize_quantile = None
        
        # Intensity rescaling options
        self.intensity_rescaler_type = 'adaptive'  # 'adaptive', 'fixed', or None
        self.intensity_rescaler_std = 1.0
        self.intensity_rescaler_fixed_min = 0.0
        self.intensity_rescaler_fixed_max = 1.0
        
        # Image filtering options (post-processing)
        self.bilateral_filter_sigma = 0.0  # Set > 0 to enable bilateral filtering
        self.median_filter_size = 0  # Set > 0 to enable median filtering
        
        # Unsharp mask filtering options
        self.unsharp_mask_amount = 0.3
        self.unsharp_mask_sigma = 1.0
        
        # Output/display options (usually not needed for training)
        self.output_folder = None
        self.show_events = False
        self.show_reconstruction = False
        self.save_reconstruction = False
        self.save_events = False
        self.event_display_mode = 'red-blue'

        self.no_normalize = False
        self.flip = False

        # Auto HDR options
        self.auto_hdr_median_filter_size = 10  # Sliding window size for HDR bounds
        self.Imin = 0.0  # Fixed intensity minimum (when auto_hdr=False)
        self.Imax = 1.0  # Fixed intensity maximum (when auto_hdr=False)
        
        # Image filtering options (post-processing)
        self.bilateral_filter_sigma = 0.0  # Set > 0 to enable bilateral filtering
        
        # Unsharp mask filtering options
        self.unsharp_mask_amount = 0.3
        self.unsharp_mask_sigma = 1.0
        
        # Output options
        self.output_folder = None
        self.dataset_name = 'default'
        self.save_events = False  # Save event previews
        
        # Display options
        self.display = False  # Show live display
        self.show_events = False  # Show events in display
        self.display_border_crop = 0  # Crop border pixels in display
        self.display_wait_time = 1  # OpenCV waitKey time

def init_dataloader(args, mode='train'):
    if mode == 'train':
        data_paths = [
            'datasets/boxes_6dof', 
            'datasets/boxes_rotation', 
            'datasets/boxes_translation',
            'datasets/calibration', 
            'datasets/dynamic_6dof', 
            'datasets/dynamic_rotation', 
            'datasets/dynamic_translation',
            'datasets/hdr_boxes', 
            'datasets/hdr_poster',
            'datasets/office_spiral', 
            'datasets/office_zigzag',
            'datasets/outdoors_running', 
            'datasets/outdoors_walking',
            'datasets/poster_6dof', 
            'datasets/poster_rotation', 
            'datasets/poster_translation',
            'datasets/shapes_6dof', 
            'datasets/shapes_rotation', 
            'datasets/shapes_translation',
            'datasets/simulation_3walls',
        ]
    else:
        data_paths = [
            'datasets/slider_close', 
            'datasets/slider_depth', 
            'datasets/slider_far',
            'datasets/slider_hdr_close', 
            'datasets/slider_hdr_far',
            'datasets/urban'
        ]

    raw_model = torch.load(args.path_to_render_model)
    arch = raw_model['arch']
    try:
        model_type = raw_model['model']
    except KeyError:
        model_type = raw_model['config']['model']

    # instantiate model
    model = eval(arch)(model_type)

    # load model weights
    model.load_state_dict(raw_model['state_dict'])

    model = model.to(args.device)
    model.eval()

    img_gt = cv2.imread(args.img_gt, cv2.IMREAD_GRAYSCALE)
    height, width = img_gt.shape
    options = ReconstructorOptions()

    reconstructor = ImageReconstructor(model, height, width, model.num_bins, options)
    
    dataset = MultiFileEMASt3RImageReader(
            folder_paths=data_paths,
            image_reconstructor=reconstructor,
            width=reconstructor.width, 
            height=reconstructor.height,
            duration_ms=args.window_duration, 
            num_bins=model.num_bins,
            shuffle=False  # Randomly order files for training
        )

    return DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)

class MultiFileEMASt3RImageReader(IterableDataset):
    """
    Event reader that yields both voxel grids and reconstructed images from multiple folders.
    Each folder should contain:
    - events.txt: event data file
    - images/frame_00000000.png, images/frame_00000001.png, etc.: ground truth frames
    """
    def __init__(self, folder_paths, image_reconstructor, width, height, 
                 duration_ms=10.0, start_index=0, num_bins=5, device='cpu',
                 shuffle=True, load_gt_images=True):
        """
        Args:
            folder_paths: List of folder paths containing events.txt and images/ subdirectory
            image_reconstructor: ImageReconstructor instance for generating images
            width, height: Spatial dimensions of the sensor
            duration_ms: Duration of each event window in milliseconds
            start_index: Starting index for reading events
            num_bins: Number of temporal bins for voxel grid
            device: PyTorch device ('cpu' or 'cuda')
            shuffle: Whether to shuffle the folder list
            load_gt_images: Whether to load ground truth images from images/ folder
        """
        self.image_reconstructor = image_reconstructor
        self.width = width
        self.height = height
        self.num_bins = num_bins
        self.device = torch.device(device)
        self.duration_s = duration_ms / 1000.0
        self.start_index = start_index
        self.event_tensor_id = 0
        self.load_gt_images = load_gt_images
        self.lines = []
        
        # Collect and validate folders
        self.folders = self._collect_and_validate_folders(folder_paths)
        
        if shuffle:
            np.random.shuffle(self.folders)
        
        print(f'Using Multi-Folder EMASt3R Image reader')
        print(f'Found {len(self.folders)} valid folders')
        print(f'Sensor dimensions: {width}x{height}')
        print(f'Voxel grid bins: {num_bins}')
        print(f'Event window duration: {duration_ms}ms')
        print(f'Load GT images: {load_gt_images}')
        
        # Initialize file reading state
        self.current_folder_index = 0
        self.current_file = None
        self.current_folder_path = None
        self.current_gt_images = []
        self.last_stamp = None
        
        # Pre-allocate voxel grid for efficiency
        self.voxel_grid_buffer = torch.zeros(num_bins, height, width, 
                                           dtype=torch.float32, device=self.device)
        
        # Open first folder
        self._open_next_folder()


    def _count_lines_wc(self, file_path):
        result = subprocess.run(['wc', '-l', file_path], stdout=subprocess.PIPE, text=True)
        return int(result.stdout.split()[0])

    def __len__(self):
        return sum(a for a in self.lines)
    
    def _collect_and_validate_folders(self, folder_paths):
        """
        Collect and validate all folders from the provided paths.
        
        Args:
            folder_paths: List of folder paths
            
        Returns:
            List of valid folder info dictionaries
        """
        valid_folders = []
        
        for folder_path in folder_paths:
            folder_path = Path(folder_path)
            
            if not folder_path.is_dir():
                print(f"Warning: Path is not a directory: {folder_path}")
                continue
            
            # Check for events.txt
            events_file = folder_path / "events.txt"
            if not events_file.exists():
                print(f"Warning: No events.txt found in: {folder_path}")
                continue
            
            # Check for images directory (optional)
            images_dir = folder_path / "images"
            gt_images = []
            if images_dir.exists() and images_dir.is_dir():
                # Find all frame images
                frame_files = sorted(images_dir.glob("frame_*.png"))
                gt_images = [str(f) for f in frame_files]
                print(f"Found {len(gt_images)} GT images in {images_dir}")
            else:
                print(f"Warning: No images/ directory found in: {folder_path}")
            
            # Count lines in events file for progress tracking
            num_lines = self._count_lines_wc(events_file)
            self.lines += [num_lines]

            # Add to valid folders
            folder_info = {
                'path': str(folder_path),
                'events_file': str(events_file),
                'gt_images': gt_images,
                'name': folder_path.name,
                'num_events': num_lines
            }
            valid_folders.append(folder_info)
            print(f"Added valid folder: {folder_path}")
        
        print(f"\033[94mTotal lines: {self.__len__()}\033[0m")

        if not valid_folders:
            raise ValueError(f"No valid folders found in provided paths: {folder_paths}")
        
        return valid_folders
    
    def _open_next_folder(self):
        """Open the next folder in the sequence."""
        if self.current_file:
            self.current_file.close()
        
        if self.current_folder_index >= len(self.folders):
            raise StopIteration("No more folders to process")
        
        folder_info = self.folders[self.current_folder_index]
        self.current_folder_path = folder_info['path']
        events_file = folder_info['events_file']
        self.current_gt_images = folder_info['gt_images']
        
        print(f"Opening folder {self.current_folder_index + 1}/{len(self.folders)}: {self.current_folder_path}")
        print(f"  Events file: {events_file}")
        print(f"  GT images: {len(self.current_gt_images)} files")
        
        # Open events file
        self.current_file = open(events_file, 'r')
        
        # Reset timestamp for new folder
        self.last_stamp = None
        self.current_gt_frame_index = 0
        self.start_index = 0
        self.event_tensor_id = 0
        
        # Skip to start index if specified
        for _ in range(self.start_index):
            try:
                next(self.current_file)
            except StopIteration:
                break
    
    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            # Single-worker
            folders = self.folders
        else:
            # Multi-worker: split folders evenly among workers
            per_worker = int(len(self.folders) / worker_info.num_workers)
            # folders must be divisible by num_workers
            if len(self.folders) % worker_info.num_workers != 0:
                raise ValueError("Number of folders must be divisible by number of workers")
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = start + per_worker if worker_id != worker_info.num_workers - 1 else len(self.folders)
            folders = self.folders[start:end]
        return self._folder_generator(folders)

    def _folder_generator(self, folders):
        """
        Generator over folders that yields:
            (reconstructed_image, voxel_grid, timestamp, gt_image, folder_info)
        """
        self.current_folder_index = 0
        while self.current_folder_index < len(folders):
            self._open_next_folder()  # open current folder
            
            while True:
                try:
                    result = self._read_next_window()
                    if result is None:
                        break
                    yield result  # <-- yield, not return
                except StopIteration:
                    break  # folder exhausted
            
            self.current_folder_index += 1

        # close the last folder file if still open
        if self.current_file:
            self.current_file.close()

    def reset(self):
        """Reset to beginning for new epoch"""
        if self.current_file:
            self.current_file.close()
        
        self.current_folder_index = 0
        self.current_file = None
        self.event_tensor_id = 0
        self._open_next_folder()
    
    def resize_image_torch(self, image, target_size=512):
        """Concise PyTorch image resizing"""
        if image is None:
            return torch.zeros((self.height, self.width), dtype=torch.float32)
        
        # Convert to tensor and ensure float32
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)
        image = image.float()
        
        h, w = image.shape[-2:]  # Works for both 2D and 3D tensors
        current_max = max(h, w)
        
        if current_max == target_size:
            return image
        
        scale = target_size / current_max
        new_size = (int(h * scale), int(w * scale))
        
        # Add batch/channel dims if needed for interpolation
        needs_unsqueeze = image.dim() == 2
        if needs_unsqueeze:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Resize
        mode = 'area' if scale < 1.0 else 'bicubic'
        resized = torch.nn.functional.interpolate(image, size=new_size, mode=mode, align_corners=False)
        
        # Remove added dimensions
        if needs_unsqueeze:
            resized = resized.squeeze(0).squeeze(0)
        elif image.dim() == 4:
            resized = resized.squeeze(0)
        
        return resized

    def _read_next_window(self):
        """Read the next event window from current folder."""
        event_list = []
        
        for line in self.current_file:
            # Parse event data
            parts = line.strip().split()
            if len(parts) != 4:
                continue  # Skip malformed lines
                
            t, x, y, pol = float(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            
            # Initialize timestamp on first event
            if self.last_stamp is None:
                self.last_stamp = t
            
            event_list.append([t, x, y, pol])
            
            # Check if we've reached the duration threshold
            if t > self.last_stamp + self.duration_s:
                self.last_stamp = t
                
                # Convert events to voxel grid
                voxel_grid = self._create_voxel_grid(event_list)
                
                self.start_index += len(event_list)
                # Generate reconstructed image
                reconstructed_image, voxel_grid = self._reconstruct_image(voxel_grid, t)
                
                # Load ground truth image if available
                gt_image = self._load_gt_image()
                
                # Create folder info
                # folder_info = {
                #     'folder_path': self.current_folder_path,
                #     'folder_index': self.current_folder_index,
                #     'folder_name': self.folders[self.current_folder_index]['name'],
                #     'event_tensor_id': self.event_tensor_id,
                #     'gt_frame_index': self.current_gt_frame_index
                # }
                
                # Increment counters and return results
                self.event_tensor_id += 1
                # scale the image to have the longest side = 512
                
                reconstructed_image = self.resize_image_torch(reconstructed_image)
                    
                # make reconstructed image a 3 channels
                reconstructed_image = reconstructed_image.repeat(3, 1, 1)
                # add a channel dimension to reconstructed_image
                # reconstructed_image = reconstructed_image[np.newaxis, :, :]
                # voxel_grid = voxel_grid[np.newaxis, :, :, :]
                return reconstructed_image, voxel_grid.clone().squeeze(0), t, gt_image #, folder_info
        
        # Handle remaining events at end of folder
        if event_list:
            voxel_grid = self._create_voxel_grid(event_list)
            self.start_index += len(event_list)
            
            reconstructed_image, voxel_grid = self._reconstruct_image(voxel_grid, event_list[-1][0])
            gt_image = self._load_gt_image()
            
            # folder_info = {
            #     'folder_path': self.current_folder_path,
            #     'folder_index': self.current_folder_index,
            #     'folder_name': self.folders[self.current_folder_index]['name'],
            #     'event_tensor_id': self.event_tensor_id,
            #     'gt_frame_index': self.current_gt_frame_index
            # }
            
            reconstructed_image = self.resize_image_torch(reconstructed_image)
                
            # make reconstructed image a 3 channels
            reconstructed_image = reconstructed_image.repeat(3, 1, 1)
            # add a channel dimension to reconstructed_image
            # reconstructed_image = reconstructed_image[np.newaxis, :, :]
            
            self.event_tensor_id += 1
            return reconstructed_image, voxel_grid.clone().squeeze(0), event_list[-1][0], gt_image
        
        # No more events in this folder
        raise StopIteration
    
    def _load_gt_image(self):
        """
        Load the next ground truth image from the current folder.
        
        Returns:
            numpy array of ground truth image, or None if not available
        """
        if not self.load_gt_images or not self.current_gt_images:
            return None
        
        # Load current GT frame (cycle through available frames if needed)
        if self.current_gt_images:
            frame_index = self.current_gt_frame_index % len(self.current_gt_images)
            gt_image_path = self.current_gt_images[frame_index]
            
            try:
                # Load as grayscale by default
                gt_image = cv2.imread(gt_image_path, cv2.IMREAD_GRAYSCALE)
                if gt_image is None:
                    print(f"Warning: Could not load GT image: {gt_image_path}")
                    return None
                
                # Ensure correct dimensions
                if gt_image.shape != (self.height, self.width):
                    gt_image = cv2.resize(gt_image, (self.width, self.height))
                
                # Increment frame index for next time
                self.current_gt_frame_index += 1
                
                return gt_image.astype(np.float32)
                
            except Exception as e:
                print(f"Error loading GT image {gt_image_path}: {e}")
                return None
        
        return None
    
    def _create_voxel_grid(self, event_list):
        """
        Create voxel grid from list of events.
        
        Args:
            event_list: List of [t, x, y, pol] events
            
        Returns:
            voxel_grid: torch tensor [num_bins, height, width]
        """
        if not event_list:
            return torch.zeros(self.num_bins, self.height, self.width, 
                             dtype=torch.float32, device=self.device)
        
        # Convert to tensor
        events_torch = torch.tensor(event_list, dtype=torch.float32, device=self.device)
        
        # Reset buffer
        self.voxel_grid_buffer.zero_()
        
        with torch.no_grad():
            # Extract event components
            ts = events_torch[:, 0].clone()
            xs = events_torch[:, 1].long()
            ys = events_torch[:, 2].long()
            pols = events_torch[:, 3]
            
            # Normalize timestamps to [0, num_bins-1]
            first_stamp = ts[0]
            last_stamp = ts[-1]
            deltaT = last_stamp - first_stamp
            
            if deltaT == 0:
                deltaT = 1.0
            
            ts = (self.num_bins - 1) * (ts - first_stamp) / deltaT
            
            # Convert polarity: 0 -> -1, keep 1 -> 1
            pols = torch.where(pols == 0, -1.0, 1.0)
            
            # Bilinear interpolation in time
            tis = torch.floor(ts).long()
            dts = ts - tis.float()
            
            vals_left = pols * (1.0 - dts)
            vals_right = pols * dts
            
            # Bounds checking
            valid_coords = (xs >= 0) & (xs < self.width) & (ys >= 0) & (ys < self.height)
            
            # Flatten voxel grid for efficient indexing
            voxel_flat = self.voxel_grid_buffer.view(-1)
            
            # Add to left time bins
            valid_left = valid_coords & (tis >= 0) & (tis < self.num_bins)
            if valid_left.any():
                indices = (tis[valid_left] * self.height * self.width + 
                          ys[valid_left] * self.width + xs[valid_left])
                voxel_flat.index_add_(0, indices, vals_left[valid_left])
            
            # Add to right time bins  
            valid_right = valid_coords & ((tis + 1) >= 0) & ((tis + 1) < self.num_bins)
            if valid_right.any():
                indices = ((tis[valid_right] + 1) * self.height * self.width + 
                          ys[valid_right] * self.width + xs[valid_right])
                voxel_flat.index_add_(0, indices, vals_right[valid_right])
        
        return self.voxel_grid_buffer.view(self.num_bins, self.height, self.width)
    
    def _reconstruct_image(self, voxel_grid, timestamp):
        """
        Reconstruct intensity image from voxel grid using the image reconstructor.
        
        Args:
            voxel_grid: torch tensor [num_bins, height, width]
            timestamp: timestamp for the reconstruction
            
        Returns:
            reconstructed_image: numpy array of reconstructed intensity image
        """
        try:
            # Use the image reconstructor to generate the intensity image
            reconstructed_image, voxel_grid = self.image_reconstructor.update_reconstruction(
                voxel_grid, self.start_index, stamp=timestamp
            )
            return reconstructed_image, voxel_grid 
            
        except Exception as e:
            print(f"Warning: Image reconstruction failed: {e}")
            # Return a placeholder image in case of failure
            return np.zeros((self.height, self.width), dtype=np.float32), voxel_grid
    
    def get_progress_info(self):
        """Get information about reading progress."""
        return {
            'current_folder_index': self.current_folder_index,
            'total_folders': len(self.folders),
            'current_folder_path': self.current_folder_path,
            'current_folder_name': self.folders[self.current_folder_index]['name'] if self.current_folder_index < len(self.folders) else None,
            'progress_percentage': (self.current_folder_index / len(self.folders)) * 100,
            'gt_frame_index': getattr(self, 'current_gt_frame_index', 0),
            'total_gt_frames': len(self.current_gt_images) if hasattr(self, 'current_gt_images') else 0
        }
    
    def get_folder_list(self):
        """Get the list of all folders to be processed."""
        return [folder['path'] for folder in self.folders]
    
    def get_current_folder_info(self):
        """Get information about the current folder being processed."""
        if self.current_folder_index < len(self.folders):
            return self.folders[self.current_folder_index].copy()
        return None
    
    def set_gt_frame_mode(self, mode='sequential'):
        """
        Set how ground truth frames are selected.
        
        Args:
            mode: 'sequential' (default), 'random', or 'synchronized'
                - sequential: cycle through frames in order
                - random: select random frames
                - synchronized: try to match timestamp (if available)
        """
        self.gt_frame_mode = mode
        print(f"GT frame selection mode set to: {mode}")

