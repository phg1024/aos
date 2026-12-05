import torch
from torch.utils.data import Dataset, ConcatDataset
import numpy as np
from PIL import Image
import os
import glob
import cv2


class BaseKeypointDataset(Dataset):
    def _read_pts(self, pts_path):
        """
        Parse .pts file.
        """
        points = []
        with open(pts_path, "r") as f:
            lines = f.readlines()

        start_idx = 0
        for i, line in enumerate(lines):
            if "{" in line:
                start_idx = i + 1
                break

        for i in range(start_idx, len(lines)):
            line = lines[i].strip()
            if "}" in line:
                break
            parts = line.split()
            if len(parts) == 2:
                points.append([float(parts[0]), float(parts[1])])

        return np.array(points, dtype=np.float32)

    def _crop_and_resize(
        self, image, keypoints, target_size=(224, 224), margin=0.2, scale_only=False
    ):
        """
        Crop face from image based on keypoints with margin, then resize.
        If scale_only is True, uses the entire image content (scaled to fit) instead of cropping.
        """
        w, h = image.size

        if scale_only:
            # Use full image bounds
            min_x, min_y = 0, 0
            max_x, max_y = w, h
        else:
            # Bounding box from keypoints
            min_x = np.min(keypoints[:, 0])
            max_x = np.max(keypoints[:, 0])
            min_y = np.min(keypoints[:, 1])
            max_y = np.max(keypoints[:, 1])

            bb_w = max_x - min_x
            bb_h = max_y - min_y

            # Add random margin (0.1 to 0.3)
            pad_x1 = bb_w * np.random.uniform(0.1, 0.3)
            pad_x2 = bb_w * np.random.uniform(0.1, 0.3)
            pad_y1 = bb_h * np.random.uniform(0.1, 0.3)
            pad_y2 = bb_h * np.random.uniform(0.1, 0.3)

            min_x = min_x - pad_x1
            min_y = min_y - pad_y1
            max_x = max_x + pad_x2
            max_y = max_y + pad_y2

        # Make square
        width = max_x - min_x
        height = max_y - min_y

        if width > height:
            center_y = (min_y + max_y) / 2
            min_y = center_y - width / 2
            max_y = center_y + width / 2
        else:
            center_x = (min_x + max_x) / 2
            min_x = center_x - height / 2
            max_x = center_x + height / 2

        # Pad with black pixels if out of bounds to maintain squareness
        min_x, min_y, max_x, max_y = int(min_x), int(min_y), int(max_x), int(max_y)

        crop_w = max_x - min_x
        crop_h = max_y - min_y

        # Create black canvas
        cropped_img = Image.new("RGB", (crop_w, crop_h), (0, 0, 0))

        # Calculate intersection logic
        src_x1 = max(0, min_x)
        src_y1 = max(0, min_y)
        src_x2 = min(w, max_x)
        src_y2 = min(h, max_y)

        if src_x2 > src_x1 and src_y2 > src_y1:
            src_crop = image.crop((src_x1, src_y1, src_x2, src_y2))

            dst_x1 = src_x1 - min_x
            dst_y1 = src_y1 - min_y

            cropped_img.paste(src_crop, (dst_x1, dst_y1))

        # Adjust keypoints relative to the full crop box (min_x, min_y)
        keypoints[:, 0] -= min_x
        keypoints[:, 1] -= min_y

        # Resize
        resized_img = cropped_img.resize(target_size, Image.BILINEAR)

        # Scale keypoints
        keypoints[:, 0] *= target_size[0] / crop_w
        keypoints[:, 1] *= target_size[1] / crop_h

        return resized_img, keypoints


class Keypoint300W(BaseKeypointDataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        if os.path.exists(root_dir):
            types = ("*.png", "*.jpg", "*.jpeg")
            for t in types:
                self.image_paths.extend(
                    glob.glob(os.path.join(root_dir, "**", t), recursive=True)
                )
            self.image_paths.sort()
            print(f"Keypoint300W: Found {len(self.image_paths)} images in {root_dir}")
        else:
            print(f"Keypoint300W: {root_dir} not found.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        pts_path = os.path.splitext(img_path)[0] + ".pts"

        if not os.path.exists(pts_path):
            raise FileNotFoundError(f"Keypoints file not found: {pts_path}")

        image = Image.open(img_path).convert("RGB")
        keypoints = self._read_pts(pts_path)

        # Crop and Resize
        image, keypoints = self._crop_and_resize(image, keypoints)

        return {"image": image, "keypoints": keypoints}


class Keypoint300VW(BaseKeypointDataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # List of (vid_path, frame_idx, pts_path)

        if os.path.exists(root_dir):
            # Structure: root/DatasetId/vid.avi, root/DatasetId/annot/*.pts
            # Iterate over directories
            subdirs = [
                os.path.join(root_dir, d)
                for d in os.listdir(root_dir)
                if os.path.isdir(os.path.join(root_dir, d))
            ]
            subdirs.sort()

            for subdir in subdirs:
                vid_path = os.path.join(subdir, "vid.avi")
                annot_dir = os.path.join(subdir, "annot")

                if not os.path.exists(vid_path) or not os.path.exists(annot_dir):
                    continue

                pts_files = sorted(glob.glob(os.path.join(annot_dir, "*.pts")))

                for pts_path in pts_files:
                    # Parse frame index from filename like '000001.pts'
                    basename = os.path.basename(pts_path)
                    try:
                        frame_idx = (
                            int(os.path.splitext(basename)[0]) - 1
                        )  # Assuming 1-based indexing in filename?
                        # Usually 300VW uses 1-based indexing for filenames. Frame 1 corresponds to 000001.pts.
                        # VideoCapture uses 0-based. So frame 1 -> index 0.
                    except ValueError:
                        continue

                    self.samples.append((vid_path, frame_idx, pts_path))

            print(f"Keypoint300VW: Found {len(self.samples)} samples in {root_dir}")
        else:
            print(f"Keypoint300VW: {root_dir} not found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid_path, frame_idx, pts_path = self.samples[idx]

        cap = cv2.VideoCapture(vid_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            # Fallback or error
            # Try next frame?
            raise IOError(f"Could not read frame {frame_idx} from {vid_path}")

        # CV2 is BGR, Convert to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)

        keypoints = self._read_pts(pts_path)

        # Crop and Resize
        image, keypoints = self._crop_and_resize(image, keypoints)

        return {"image": image, "keypoints": keypoints}


from torch.utils.data import Dataset, ConcatDataset, random_split

# ... existing classes ...


def FacialKeypointDataset(val_split=0.1):
    # Factory function to return combined dataset
    ds_300w = Keypoint300W(root_dir=os.environ.get("DATA_300W", "data/300W"))
    ds_300vw = Keypoint300VW(root_dir=os.environ.get("DATA_300VW", "data/300VW"))

    # Check if either is empty
    datasets = []
    if len(ds_300w) > 0:
        datasets.append(ds_300w)
    if len(ds_300vw) > 0:
        datasets.append(ds_300vw)

    if not datasets:
        print("Warning: No datasets found. Returning empty Dummy-like?")
        # Return empty 300W
        full_ds = ds_300w
    else:
        full_ds = ConcatDataset(datasets)

    # Split
    total_len = len(full_ds)
    val_len = int(total_len * val_split)
    train_len = total_len - val_len

    # Fix seed for reproducibility check
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_ds, [train_len, val_len], generator=gen)

    return train_ds, val_ds


if __name__ == "__main__":
    # Test
    train_ds, val_ds = FacialKeypointDataset()
    print(f"Train Length: {len(train_ds)}")
    print(f"Val Length: {len(val_ds)}")
    if len(train_ds) > 0:
        s = train_ds[0]
        print("Sample 0 keypoints:", s["keypoints"].shape)
