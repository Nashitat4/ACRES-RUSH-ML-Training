"""Tools for turning labeled videos into an image dataset.

Settings used for the current RUSH work
---------------------------------------
- ``frame_step=1`` saves every frame in the video.
- The video FPS is read from the file. It is not set to 30 in the code.
- Frames are saved as PNG files.
- Segment start and end times are used exactly as written in the CSV.
- Checkpoint IDs are numbers. Rows without a numeric checkpoint are ignored.
- Frames outside the labeled segments are saved as ``No_Checkpoint``.
- Label folders are copies. The original extracted frames are also kept.
- The CSV file is the main record of every frame and its label.

The main function is ``create_labeled_frame_dataset``. It needs a video path,
a labeled segment file, and the RUSH dataset folder.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import shutil

import cv2
import pandas as pd


# Main idea:
# video -> saved frames -> timestamps -> checkpoint labels -> label folders
#
# The segment CSV gives the checkpoint start and end times.
# The video FPS is only used to find the time of each frame.


# ============================================================
# DEFAULT SETTINGS
# ============================================================

# These are defaults only. They can be changed from the notebook.
DEFAULT_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_SEGMENT_EXTENSIONS = (".csv", ".xlsx", ".xls")
DEFAULT_BACKGROUND_LABEL = "No_Checkpoint"
DEFAULT_LABEL_PREFIX = "Checkpoint_"
DEFAULT_VIDEO_ID_PATTERN = (
    r"[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}"
)


@dataclass(frozen=True)
class FrameSettings:
    """Settings for saving video frames."""

    frame_step: int = 1          # 1 saves every frame; 2 saves every other frame.
    image_format: str = "png"   # PNG keeps the original image quality.
    filename_prefix: str = "frame"  # Example: frame_000001.png.
    png_compression: int = 3     # 0 is fastest; 9 makes the smallest PNG file.
    jpeg_quality: int = 95       # Used only when image_format is JPG or JPEG.


@dataclass(frozen=True)
class LabelSettings:
    """Settings for turning segment times into frame labels."""

    background_label: str = DEFAULT_BACKGROUND_LABEL  # Frames outside segments.
    label_prefix: str = DEFAULT_LABEL_PREFIX  # Makes names like Checkpoint_0.
    include_end_time: bool = True  # Include a frame exactly at the end time.
    overlap_policy: str = "last"  # A later segment wins if two segments overlap.


@dataclass(frozen=True)
class SegmentColumns:
    """Column names used in the segment file."""

    checkpoint: str = "Checkpoint"  # Checkpoint number.
    start_time: str = "Start Time (s)"  # Segment start in seconds.
    end_time: str = "End Time (s)"  # Segment end in seconds.
    duration: str | None = "Duration (s)"
    start_frame: str | None = "Start Frame"
    end_frame: str | None = "End Frame"
    path_length: str | None = "Path Length (cm)"
    rotation: str | None = "Rotation (deg)"
    motions: str | None = "Motions"
    numeric_checkpoints: bool = True  # Ignore summary rows without a number.

    def rename_map(self):
        """Return the standard names used inside this library."""
        names = {
            self.checkpoint: "checkpoint",
            self.start_time: "start_time_seconds",
            self.end_time: "end_time_seconds",
        }
        optional_names = {
            self.duration: "duration_seconds",
            self.start_frame: "start_frame",
            self.end_frame: "end_frame",
            self.path_length: "path_length_cm",
            self.rotation: "rotation_degrees",
            self.motions: "motions",
        }
        names.update({
            source_name: standard_name
            for source_name, standard_name in optional_names.items()
            if source_name is not None
        })
        return names


@dataclass(frozen=True)
class LabelFolderSettings:
    """Settings for making one image folder for each label."""

    enabled: bool = True  # True creates frames_by_label.
    file_action: str = "copy"  # Copy keeps the original extracted frames.
    expected_labels: tuple[str, ...] | None = None  # Also makes empty folders.
    add_video_id_to_filename: bool = True  # Prevents duplicate frame names.


# ============================================================
# BASIC HELPERS
# ============================================================

def _to_path(path, name):
    """Convert a value to a Path and check that it was given."""
    if path is None:
        raise ValueError(f"{name} cannot be None.")
    return Path(path)


def _safe_name(value):
    """Make a name safe to use as a folder or filename."""
    safe_value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    if not safe_value:
        raise ValueError(f"Could not make a safe name from: {value!r}")
    return safe_value


def _clean_extensions(extensions):
    """Allow extensions with or without a leading dot."""
    return tuple(
        str(extension).lower()
        if str(extension).startswith(".")
        else f".{str(extension).lower()}"
        for extension in extensions
    )


def make_checkpoint_labels(
    number_of_checkpoints,
    first_checkpoint=0,
    label_prefix=DEFAULT_LABEL_PREFIX,
    background_label=DEFAULT_BACKGROUND_LABEL,
):
    """Create the full list of checkpoint labels.

    The current RUSH work uses 11 checkpoints numbered 0 through 10.
    ``No_Checkpoint`` is added so those frames can still be saved.
    """
    if not isinstance(number_of_checkpoints, int) or number_of_checkpoints < 1:
        raise ValueError("number_of_checkpoints must be 1 or greater.")

    labels = tuple(
        f"{label_prefix}{checkpoint}"
        for checkpoint in range(
            first_checkpoint,
            first_checkpoint + number_of_checkpoints,
        )
    )

    if background_label is None:
        return labels

    return labels + (str(background_label),)


# ============================================================
# FOLDER SETUP
# ============================================================

def create_rush_dataset_folders(dataset_root, folder_names=None):
    """Create the folder layout used by the RUSH dataset."""
    dataset_root = _to_path(dataset_root, "dataset_root")

    names = {
        "inputs": "inputs",
        "exports": "exports",
        "segments": "segments",
        "videos": "videos",
        "original": "original",
        "preprocessed": "preprocessed",
        "processed": "processed",
        "frames": "frames",
        "frames_by_label": "frames_by_label",
        "annotations": "annotations",
    }

    if folder_names is not None:
        names.update(folder_names)

    inputs = dataset_root / names["inputs"]
    videos = inputs / names["videos"]
    processed = dataset_root / names["processed"]

    folders = {
        "dataset_root": dataset_root,
        "inputs": inputs,
        "exports": inputs / names["exports"],
        "segments": inputs / names["segments"],
        "videos": videos,
        "original_videos": videos / names["original"],
        "preprocessed_videos": videos / names["preprocessed"],
        "processed": processed,
        "frames": processed / names["frames"],
        "frames_by_label": processed / names["frames_by_label"],
        "annotations": processed / names["annotations"],
    }

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    return folders


# ============================================================
# FILE SEARCH HELPERS
# ============================================================

def find_files_by_extension(folder, extensions, recursive=False):
    """Find files with the requested extensions."""
    folder = _to_path(folder, "folder")

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Expected a folder: {folder}")

    allowed_extensions = set(_clean_extensions(extensions))
    files = folder.rglob("*") if recursive else folder.glob("*")

    return sorted(
        file
        for file in files
        if file.is_file() and file.suffix.lower() in allowed_extensions
    )


def find_one_file(folder, extensions, multiple_file_policy="error"):
    """Find one file without silently choosing the wrong file."""
    files = find_files_by_extension(folder, extensions)

    if not files:
        raise FileNotFoundError(f"No matching file found in: {folder}")

    if len(files) > 1 and multiple_file_policy == "error":
        file_names = ", ".join(file.name for file in files)
        raise ValueError(f"More than one matching file was found: {file_names}")

    if multiple_file_policy not in {"error", "first"}:
        raise ValueError("multiple_file_policy must be 'error' or 'first'.")

    return files[0]


def show_path_status(path, name):
    """Print a quick path check in the notebook."""
    path = _to_path(path, name)
    print(f"{name}: {path}")
    print(f"Exists: {path.exists()}")


def extract_file_id(file_path, id_pattern=DEFAULT_VIDEO_ID_PATTERN):
    """Get a video ID from a filename using a chosen pattern."""
    file_path = _to_path(file_path, "file_path")
    match = re.search(id_pattern, file_path.name)

    if match is None:
        return None

    return match.group(0)


def build_video_manifest(
    videos_folder,
    segments_folder,
    exports_folder=None,
    video_extensions=DEFAULT_VIDEO_EXTENSIONS,
    id_pattern=DEFAULT_VIDEO_ID_PATTERN,
    segment_name_template="segments_{video_id}.csv",
    export_name_template="export_{video_id}.csv",
    require_export=False,
):
    """Match each video with its segment and optional export file.

    A video is ready for labeling when its segment file exists. Set
    ``require_export=True`` only when an experiment also needs an export file.
    """
    videos_folder = _to_path(videos_folder, "videos_folder")
    segments_folder = _to_path(segments_folder, "segments_folder")
    exports_folder = (
        _to_path(exports_folder, "exports_folder")
        if exports_folder is not None
        else None
    )

    video_files = find_files_by_extension(
        videos_folder,
        video_extensions,
    )
    records = []

    for video_path in video_files:
        video_id = extract_file_id(video_path, id_pattern=id_pattern)

        if video_id is None:
            records.append(
                {
                    "video_id": None,
                    "video_path": video_path,
                    "segment_path": None,
                    "export_path": None,
                    "has_segment": False,
                    "has_export": False,
                    "is_labeled": False,
                    "status": "No matching video ID in filename",
                }
            )
            continue

        segment_path = segments_folder / segment_name_template.format(
            video_id=video_id
        )
        export_path = (
            exports_folder / export_name_template.format(video_id=video_id)
            if exports_folder is not None
            else None
        )
        has_segment = segment_path.exists()
        has_export = export_path.exists() if export_path is not None else False
        is_labeled = has_segment and (has_export if require_export else True)

        if is_labeled:
            status = "Ready"
        elif not has_segment:
            status = "Missing segment file"
        else:
            status = "Missing export file"

        records.append(
            {
                "video_id": video_id,
                "video_path": video_path,
                "segment_path": segment_path,
                "export_path": export_path,
                "has_segment": has_segment,
                "has_export": has_export,
                "is_labeled": is_labeled,
                "status": status,
            }
        )

    return pd.DataFrame(
        records,
        columns=[
            "video_id",
            "video_path",
            "segment_path",
            "export_path",
            "has_segment",
            "has_export",
            "is_labeled",
            "status",
        ],
    )


# ============================================================
# VIDEO INFORMATION
# ============================================================

def open_video(video_path):
    """Open a video with OpenCV."""
    video_path = _to_path(video_path, "video_path")

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    return video


def get_video_info(video_path):
    """Read the FPS, frame count, length, and image size from a video."""
    video_path = _to_path(video_path, "video_path")
    video = open_video(video_path)

    fps = float(video.get(cv2.CAP_PROP_FPS))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video.release()

    if fps <= 0:
        raise ValueError(f"The video has an invalid FPS value: {fps}")

    duration_seconds = total_frames / fps

    return {
        "video_path": str(video_path),
        "video_id": video_path.stem,
        "file_name": video_path.name,
        "fps": fps,
        "seconds_per_frame": 1 / fps,
        "total_frames": total_frames,
        "duration_seconds": duration_seconds,
        "duration_minutes": duration_seconds / 60,
        "width": width,
        "height": height,
    }


# ============================================================
# FRAME EXTRACTION
# ============================================================

def validate_frame_settings(settings):
    """Check frame settings before starting extraction."""
    if not isinstance(settings.frame_step, int) or settings.frame_step < 1:
        raise ValueError("frame_step must be a whole number of 1 or greater.")

    image_format = settings.image_format.lower().lstrip(".")

    if image_format not in {"png", "jpg", "jpeg"}:
        raise ValueError("image_format must be 'png', 'jpg', or 'jpeg'.")

    if not 0 <= settings.png_compression <= 9:
        raise ValueError("png_compression must be between 0 and 9.")

    if not 0 <= settings.jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")


def save_frame_image(frame, image_path, settings=FrameSettings()):
    """Save one frame using the selected image settings."""
    image_path = _to_path(image_path, "image_path")
    extension = image_path.suffix.lower()

    save_options = []

    if extension == ".png":
        save_options = [
            cv2.IMWRITE_PNG_COMPRESSION,
            int(settings.png_compression),
        ]

    if extension in {".jpg", ".jpeg"}:
        save_options = [
            cv2.IMWRITE_JPEG_QUALITY,
            int(settings.jpeg_quality),
        ]

    saved = cv2.imwrite(str(image_path), frame, save_options)

    if not saved:
        raise IOError(f"Could not save frame: {image_path}")


def create_frame_record(
    video_path,
    video_id,
    original_frame_number,
    saved_frame_number,
    timestamp_seconds,
    image_name,
    image_path,
    frame_step,
):
    """Create one row for the frame metadata CSV."""
    return {
        "video_file": Path(video_path).name,
        "video_id": video_id,
        "original_frame_number": int(original_frame_number),
        "saved_frame_number": int(saved_frame_number),
        "timestamp_seconds": float(timestamp_seconds),
        "image_name": image_name,
        "image_path": str(Path(image_path).resolve()),
        "frame_step": int(frame_step),
    }


def extract_frames(
    video_path,
    frames_folder,
    metadata_path=None,
    settings=FrameSettings(),
    video_id=None,
    overwrite=False,
):
    """Extract frames and save a metadata CSV.

    ``frame_step=1`` saves every frame. A larger value saves every Nth frame.
    The timestamp comes from the frame number and the FPS read from the video.
    """
    validate_frame_settings(settings)

    video_path = _to_path(video_path, "video_path")
    frames_folder = _to_path(frames_folder, "frames_folder")
    frames_folder.mkdir(parents=True, exist_ok=True)

    video_id = _safe_name(video_id if video_id is not None else video_path.stem)
    image_format = settings.image_format.lower().lstrip(".")

    if metadata_path is not None:
        metadata_path = _to_path(metadata_path, "metadata_path")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        if metadata_path.exists() and not overwrite:
            raise FileExistsError(
                f"Metadata already exists: {metadata_path}. "
                "Set overwrite=True to replace it."
            )

    video = open_video(video_path)
    fps = float(video.get(cv2.CAP_PROP_FPS))

    if fps <= 0:
        video.release()
        raise ValueError(f"The video has an invalid FPS value: {fps}")

    frame_records = []
    original_frame_number = 0
    saved_frame_number = 0

    try:
        while True:
            success, frame = video.read()

            if not success:
                break

            if original_frame_number % settings.frame_step == 0:
                image_name = (
                    f"{settings.filename_prefix}_"
                    f"{saved_frame_number:06d}.{image_format}"
                )
                image_path = frames_folder / image_name

                if image_path.exists() and not overwrite:
                    raise FileExistsError(
                        f"Frame already exists: {image_path}. "
                        "Set overwrite=True to replace it."
                    )

                save_frame_image(frame, image_path, settings=settings)

                frame_records.append(
                    create_frame_record(
                        video_path=video_path,
                        video_id=video_id,
                        original_frame_number=original_frame_number,
                        saved_frame_number=saved_frame_number,
                        timestamp_seconds=original_frame_number / fps,
                        image_name=image_name,
                        image_path=image_path,
                        frame_step=settings.frame_step,
                    )
                )

                saved_frame_number += 1

            original_frame_number += 1

    finally:
        video.release()

    frames_metadata = pd.DataFrame(frame_records)

    if metadata_path is not None:
        frames_metadata.to_csv(metadata_path, index=False)

    return frames_metadata


def validate_existing_output_policy(existing_output_policy):
    """Check how existing generated files should be handled."""
    allowed_policies = {"reuse", "overwrite", "error"}

    if existing_output_policy not in allowed_policies:
        raise ValueError(
            "existing_output_policy must be 'reuse', 'overwrite', or 'error'."
        )


def load_reusable_frames(
    video_path,
    frames_folder,
    metadata_path,
    settings=FrameSettings(),
):
    """Return saved frames when they are complete and match the settings."""
    video_path = _to_path(video_path, "video_path")
    frames_folder = _to_path(frames_folder, "frames_folder")
    metadata_path = _to_path(metadata_path, "metadata_path")

    if not metadata_path.exists():
        return None, "No saved metadata was found."

    try:
        frames_metadata = pd.read_csv(metadata_path)
    except Exception as error:
        return None, f"The saved metadata could not be read: {error}"

    required_columns = {
        "image_name",
        "image_path",
        "timestamp_seconds",
        "frame_step",
    }
    missing_columns = required_columns.difference(frames_metadata.columns)

    if missing_columns:
        return None, f"Saved metadata is missing columns: {sorted(missing_columns)}"

    if frames_metadata.empty:
        return None, "The saved metadata is empty."

    saved_steps = set(frames_metadata["frame_step"].dropna().astype(int))

    if saved_steps != {settings.frame_step}:
        return None, "The saved frame_step does not match the current setting."

    expected_extension = f".{settings.image_format.lower().lstrip('.')}"
    saved_extensions = {
        Path(image_name).suffix.lower()
        for image_name in frames_metadata["image_name"]
    }

    if saved_extensions != {expected_extension}:
        return None, "The saved image format does not match the current setting."

    expected_prefix = f"{settings.filename_prefix}_"

    if not frames_metadata["image_name"].astype(str).str.startswith(
        expected_prefix
    ).all():
        return None, "The saved frame names do not match the current setting."

    # Older CSV files may contain relative paths. Fix them before checking.
    fixed_paths = []

    for _, frame_row in frames_metadata.iterrows():
        image_path = Path(str(frame_row["image_path"]))

        if not image_path.is_absolute():
            image_path = frames_folder / str(frame_row["image_name"])

        fixed_paths.append(str(image_path.resolve()))

    frames_metadata["image_path"] = fixed_paths
    missing_images = [
        image_path
        for image_path in fixed_paths
        if not Path(image_path).exists()
    ]

    if missing_images:
        return None, f"{len(missing_images)} saved frame images are missing."

    video_info = get_video_info(video_path)
    expected_count = (
        video_info["total_frames"] + settings.frame_step - 1
    ) // settings.frame_step

    if len(frames_metadata) != expected_count:
        return None, (
            f"Expected {expected_count} saved frames but found "
            f"{len(frames_metadata)}."
        )

    if video_path.stat().st_mtime > metadata_path.stat().st_mtime:
        return None, "The video file is newer than the saved metadata."

    return frames_metadata, "Complete saved frames and metadata were found."


# ============================================================
# FRAME PREVIEW
# ============================================================

def find_frame_at_timestamp(frames_metadata, timestamp_seconds):
    """Find the saved frame closest to a requested time."""
    if frames_metadata.empty:
        raise ValueError("frames_metadata is empty.")

    if "timestamp_seconds" not in frames_metadata.columns:
        raise ValueError("frames_metadata needs a timestamp_seconds column.")

    closest_index = (
        frames_metadata["timestamp_seconds"]
        .sub(timestamp_seconds)
        .abs()
        .idxmin()
    )

    return frames_metadata.loc[closest_index]


def show_frame_at_timestamp(
    frames_metadata,
    timestamp_seconds,
    figsize=(5, 7),
):
    """Show the saved frame closest to a requested time."""
    import matplotlib.pyplot as plt

    frame_row = find_frame_at_timestamp(
        frames_metadata,
        timestamp_seconds,
    )

    image_path = Path(frame_row["image_path"])

    if not image_path.exists():
        raise FileNotFoundError(f"Frame not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"OpenCV could not read: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=figsize)
    plt.imshow(image)
    plt.axis("off")
    plt.title(
        f"Requested: {timestamp_seconds:.2f}s | "
        f"Closest: {frame_row['timestamp_seconds']:.2f}s | "
        f"Frame: {int(frame_row['original_frame_number'])}"
    )
    plt.show()

    return frame_row


def show_frame_at_percentage(
    frames_metadata,
    percentage,
    figsize=(5, 7),
):
    """Show a frame from a chosen percentage of the video."""
    if not 0 <= percentage <= 100:
        raise ValueError("percentage must be between 0 and 100.")

    max_time = frames_metadata["timestamp_seconds"].max()
    timestamp_seconds = percentage / 100 * max_time

    return show_frame_at_timestamp(
        frames_metadata,
        timestamp_seconds,
        figsize=figsize,
    )


def show_one_frame_per_label(
    labeled_frames,
    excluded_labels=(DEFAULT_BACKGROUND_LABEL,),
    label_column="label",
    image_path_columns=("organized_image_path", "image_path"),
    figsize=(5, 7),
):
    """Show the first saved image from each selected label."""
    import matplotlib.pyplot as plt

    if label_column not in labeled_frames.columns:
        raise ValueError(f"Column not found: {label_column}")

    image_path_column = next(
        (
            column
            for column in image_path_columns
            if column in labeled_frames.columns
        ),
        None,
    )

    if image_path_column is None:
        raise ValueError(
            f"No image path column was found. Checked: {image_path_columns}"
        )

    excluded_labels = set(excluded_labels or ())
    selected_frames = labeled_frames.loc[
        ~labeled_frames[label_column].isin(excluded_labels)
    ]

    for label in sorted(selected_frames[label_column].dropna().unique()):
        frame_row = selected_frames.loc[
            selected_frames[label_column].eq(label)
        ].iloc[0]
        image_path = Path(frame_row[image_path_column])

        if not image_path.exists():
            raise FileNotFoundError(f"Frame not found: {image_path}")

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"OpenCV could not read: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=figsize)
        plt.imshow(image)
        plt.axis("off")
        plt.title(str(label))
        plt.show()


# ============================================================
# SEGMENT FILE READING
# ============================================================

def read_table(file_path, read_options=None):
    """Read a CSV or Excel file."""
    file_path = _to_path(file_path, "file_path")

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    options = dict(read_options or {})
    extension = file_path.suffix.lower()

    if extension == ".csv":
        return pd.read_csv(file_path, **options)

    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, **options)

    raise ValueError("The segment file must be CSV, XLSX, or XLS.")


def validate_segment_columns(segment_data, columns=SegmentColumns()):
    """Check the three segment columns needed for labeling."""
    required_columns = [
        columns.checkpoint,
        columns.start_time,
        columns.end_time,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in segment_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing segment columns: {missing_columns}. "
            f"Available columns: {list(segment_data.columns)}"
        )


def convert_segment_columns_to_numeric(segment_data):
    """Convert time and measurement columns to numbers."""
    segment_data = segment_data.copy()

    numeric_columns = (
        "start_frame",
        "end_frame",
        "start_time_seconds",
        "end_time_seconds",
        "duration_seconds",
        "path_length_cm",
        "rotation_degrees",
        "motions",
    )

    for column in numeric_columns:
        if column in segment_data.columns:
            segment_data[column] = pd.to_numeric(
                segment_data[column],
                errors="coerce",
            )

    return segment_data


def clean_segment_data(
    segment_data,
    columns=SegmentColumns(),
    drop_invalid_rows=True,
):
    """Clean the segment file and use standard column names."""
    validate_segment_columns(segment_data, columns=columns)

    rename_map = {
        old_name: new_name
        for old_name, new_name in columns.rename_map().items()
        if old_name in segment_data.columns
    }

    segment_data = segment_data.copy().rename(columns=rename_map)
    segment_data = convert_segment_columns_to_numeric(segment_data)

    required_columns = [
        "checkpoint",
        "start_time_seconds",
        "end_time_seconds",
    ]

    if columns.numeric_checkpoints:
        segment_data["checkpoint"] = pd.to_numeric(
            segment_data["checkpoint"],
            errors="coerce",
        )

    if drop_invalid_rows:
        segment_data = segment_data.dropna(
            subset=required_columns
        )
    elif segment_data[required_columns].isna().any().any():
        invalid_rows = segment_data.index[
            segment_data[required_columns].isna().any(axis=1)
        ].tolist()
        raise ValueError(f"Invalid segment values in rows: {invalid_rows}")

    if segment_data.empty:
        raise ValueError("No valid labeled segments were found.")

    if (segment_data["start_time_seconds"] < 0).any():
        raise ValueError("Segment start times cannot be negative.")

    if (
        segment_data["end_time_seconds"]
        < segment_data["start_time_seconds"]
    ).any():
        raise ValueError("A segment end time is before its start time.")

    if columns.numeric_checkpoints:
        segment_data["checkpoint"] = segment_data["checkpoint"].astype(int)

    return segment_data.sort_values(
        "start_time_seconds"
    ).reset_index(drop=True)


def read_segment_file(
    segment_path,
    columns=SegmentColumns(),
    read_options=None,
    drop_invalid_rows=True,
):
    """Read and clean a labeled segment file."""
    segment_data = read_table(
        segment_path,
        read_options=read_options,
    )

    return clean_segment_data(
        segment_data,
        columns=columns,
        drop_invalid_rows=drop_invalid_rows,
    )


# ============================================================
# FRAME LABELING
# ============================================================

def validate_labeling_inputs(frames_metadata, segments):
    """Check the columns needed to label frames."""
    frame_columns = [
        "timestamp_seconds",
        "image_name",
        "image_path",
    ]
    segment_columns = [
        "checkpoint",
        "start_time_seconds",
        "end_time_seconds",
    ]

    missing_frame_columns = [
        column
        for column in frame_columns
        if column not in frames_metadata.columns
    ]
    missing_segment_columns = [
        column
        for column in segment_columns
        if column not in segments.columns
    ]

    if missing_frame_columns:
        raise ValueError(
            f"Frame metadata is missing: {missing_frame_columns}"
        )

    if missing_segment_columns:
        raise ValueError(
            f"Segment data is missing: {missing_segment_columns}"
        )


def _clean_checkpoint_value(checkpoint):
    """Keep checkpoint 0 from becoming checkpoint 0.0."""
    if hasattr(checkpoint, "is_integer") and checkpoint.is_integer():
        return int(checkpoint)

    return checkpoint


def create_empty_frame_labels(
    frames_metadata,
    background_label=DEFAULT_BACKGROUND_LABEL,
):
    """Start every frame as No_Checkpoint."""
    labeled_frames = frames_metadata.copy()
    labeled_frames["checkpoint"] = pd.NA
    labeled_frames["label"] = background_label
    labeled_frames["segment_index"] = pd.NA

    return labeled_frames


def get_segment_frame_mask(
    labeled_frames,
    start_time,
    end_time,
    include_end_time=True,
):
    """Find the frames inside one segment."""
    after_start = labeled_frames["timestamp_seconds"] >= start_time

    if include_end_time:
        before_end = labeled_frames["timestamp_seconds"] <= end_time
    else:
        before_end = labeled_frames["timestamp_seconds"] < end_time

    return after_start & before_end


def apply_segment_label(
    labeled_frames,
    segment,
    segment_index,
    settings=LabelSettings(),
):
    """Apply one checkpoint label to its matching frames."""
    if settings.overlap_policy not in {"error", "first", "last"}:
        raise ValueError(
            "overlap_policy must be 'error', 'first', or 'last'."
        )

    checkpoint = _clean_checkpoint_value(segment["checkpoint"])
    start_time = float(segment["start_time_seconds"])
    end_time = float(segment["end_time_seconds"])

    mask = get_segment_frame_mask(
        labeled_frames,
        start_time,
        end_time,
        include_end_time=settings.include_end_time,
    )

    already_labeled = (
        mask
        & labeled_frames["label"].ne(settings.background_label)
    )

    if already_labeled.any() and settings.overlap_policy == "error":
        overlap_times = labeled_frames.loc[
            already_labeled,
            "timestamp_seconds",
        ]
        raise ValueError(
            "Two labeled segments overlap between "
            f"{overlap_times.min():.3f}s and "
            f"{overlap_times.max():.3f}s."
        )

    if settings.overlap_policy == "first":
        mask = mask & labeled_frames["label"].eq(
            settings.background_label
        )

    label = f"{settings.label_prefix}{checkpoint}"

    labeled_frames.loc[mask, "checkpoint"] = checkpoint
    labeled_frames.loc[mask, "label"] = label
    labeled_frames.loc[mask, "segment_index"] = segment_index

    return labeled_frames


def assign_checkpoint_labels(
    frames_metadata,
    segments,
    output_path=None,
    settings=LabelSettings(),
    overwrite=False,
):
    """Label all extracted frames using the segment file."""
    validate_labeling_inputs(frames_metadata, segments)

    labeled_frames = create_empty_frame_labels(
        frames_metadata,
        background_label=settings.background_label,
    )

    for segment_index, segment in segments.iterrows():
        labeled_frames = apply_segment_label(
            labeled_frames,
            segment,
            segment_index,
            settings=settings,
        )

    if output_path is not None:
        output_path = _to_path(output_path, "output_path")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Labels already exist: {output_path}. "
                "Set overwrite=True to replace them."
            )

        labeled_frames.to_csv(output_path, index=False)

    return labeled_frames


def keep_checkpoint_frames(
    labeled_frames,
    background_label=DEFAULT_BACKGROUND_LABEL,
):
    """Return checkpoint frames without deleting No_Checkpoint data."""
    return labeled_frames.loc[
        labeled_frames["label"].ne(background_label)
    ].reset_index(drop=True)


def summarize_frame_labels(labeled_frames, label_column="label"):
    """Count how many frames belong to each label."""
    if label_column not in labeled_frames.columns:
        raise ValueError(f"Column not found: {label_column}")

    label_counts = labeled_frames[label_column].value_counts(dropna=False)
    summary = label_counts.rename("frame_count").to_frame()
    summary["percentage"] = (
        100 * summary["frame_count"] / len(labeled_frames)
    ).round(2)

    return summary.reset_index(names=label_column)


# ============================================================
# LABEL FOLDERS
# ============================================================

def validate_label_folder_settings(settings):
    """Check settings before organizing frame images."""
    if settings.file_action not in {"copy", "move"}:
        raise ValueError("file_action must be 'copy' or 'move'.")


def organize_frames_by_label(
    labeled_frames,
    label_folder,
    settings=LabelFolderSettings(),
    existing_file_policy="reuse",
    return_report=False,
    overwrite=None,
):
    """Copy or move frames into one folder for each label.

    Copy is the current setting. It keeps the original extracted frames and
    adds ``organized_image_path`` to the labeled CSV.
    """
    if overwrite is not None:
        existing_file_policy = "overwrite" if overwrite else "error"

    validate_label_folder_settings(settings)
    validate_existing_output_policy(existing_file_policy)

    labeled_frames = labeled_frames.copy()
    label_folder = _to_path(label_folder, "label_folder")
    label_folder.mkdir(parents=True, exist_ok=True)

    required_columns = [
        "label",
        "image_name",
        "image_path",
        "video_id",
    ]
    missing_columns = [
        column
        for column in required_columns
        if column not in labeled_frames.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Cannot organize frames. Missing columns: {missing_columns}"
        )

    found_labels = (
        labeled_frames["label"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    expected_labels = list(settings.expected_labels or ())
    all_labels = list(dict.fromkeys(expected_labels + found_labels))

    label_paths = {
        label: label_folder / _safe_name(label)
        for label in all_labels
    }

    for folder in label_paths.values():
        folder.mkdir(parents=True, exist_ok=True)

    organized_paths = []
    created_count = 0
    reused_count = 0
    replaced_count = 0

    for index, frame_row in labeled_frames.iterrows():
        source_path = Path(frame_row["image_path"])

        image_name = frame_row["image_name"]

        if settings.add_video_id_to_filename:
            image_name = f"{_safe_name(frame_row['video_id'])}_{image_name}"

        destination_path = (
            label_paths[str(frame_row["label"])] / image_name
        )
        destination_existed = destination_path.exists()

        if destination_existed:
            if existing_file_policy == "error":
                raise FileExistsError(
                    f"Organized frame already exists: {destination_path}."
                )

            if existing_file_policy == "reuse":
                organized_paths.append(str(destination_path.resolve()))
                reused_count += 1
                continue

        if not source_path.exists():
            raise FileNotFoundError(f"Frame not found: {source_path}")

        if settings.file_action == "copy":
            shutil.copy2(source_path, destination_path)
        else:
            if destination_path.exists():
                destination_path.unlink()

            shutil.move(str(source_path), str(destination_path))
            labeled_frames.at[index, "image_path"] = str(
                destination_path.resolve()
            )

        organized_paths.append(str(destination_path.resolve()))

        if existing_file_policy == "overwrite" and destination_existed:
            replaced_count += 1
        else:
            created_count += 1

    labeled_frames["organized_image_path"] = organized_paths

    folder_report = {
        "created": created_count,
        "reused": reused_count,
        "replaced": replaced_count,
        "total": len(labeled_frames),
    }

    if return_report:
        return labeled_frames, folder_report

    return labeled_frames


# ============================================================
# FULL VIDEO PIPELINE
# ============================================================

def create_video_output_paths(dataset_root, video_path, video_id=None):
    """Create unique output paths for one video."""
    folders = create_rush_dataset_folders(dataset_root)
    video_path = _to_path(video_path, "video_path")
    video_id = _safe_name(video_id if video_id is not None else video_path.stem)

    return {
        **folders,
        "video_id": video_id,
        "video": video_path,
        "video_frames": folders["frames"] / video_id,
        "frames_metadata": (
            folders["annotations"]
            / f"{video_id}_frames_metadata.csv"
        ),
        "labeled_frames": (
            folders["annotations"]
            / f"{video_id}_labeled_frames.csv"
        ),
    }


def print_video_processing_report(report):
    """Print a short explanation of what happened to one video."""
    print(f"\nVideo: {report['video_id']}")
    print(f"Frames: {report['frames_action']}")
    print(f"Frame check: {report['frames_reason']}")
    print(f"Labels: {report['labels_action']}")
    print(f"Label folders: {report['label_folders_action']}")
    print(f"Total frame rows: {report['total_frames']}")


def create_labeled_frame_dataset(
    video_path,
    segment_path,
    dataset_root,
    frame_settings=FrameSettings(),
    label_settings=LabelSettings(),
    segment_columns=SegmentColumns(),
    label_folder_settings=LabelFolderSettings(),
    segment_read_options=None,
    video_id=None,
    existing_output_policy="reuse",
    show_report=True,
    overwrite=None,
):
    """Extract or reuse frames, then label and organize one video.

    ``reuse`` is the automatic setting. Complete saved frames are reused.
    Missing or incomplete frames are rebuilt. ``overwrite`` always rebuilds,
    while ``error`` stops when generated files already exist.
    """
    if overwrite is not None:
        existing_output_policy = "overwrite" if overwrite else "error"

    validate_existing_output_policy(existing_output_policy)

    # Make separate output names for this video.
    paths = create_video_output_paths(
        dataset_root=dataset_root,
        video_path=video_path,
        video_id=video_id,
    )

    frames_metadata = None
    frames_reason = "A new extraction was requested."

    # Reuse complete frames when the automatic policy is selected.
    if existing_output_policy == "reuse":
        frames_metadata, frames_reason = load_reusable_frames(
            video_path=video_path,
            frames_folder=paths["video_frames"],
            metadata_path=paths["frames_metadata"],
            settings=frame_settings,
        )

    if existing_output_policy == "error" and paths["frames_metadata"].exists():
        raise FileExistsError(
            f"Metadata already exists: {paths['frames_metadata']}"
        )

    # Extract only when saved frames cannot be reused.
    if frames_metadata is None:
        frames_metadata = extract_frames(
            video_path=video_path,
            frames_folder=paths["video_frames"],
            metadata_path=paths["frames_metadata"],
            settings=frame_settings,
            video_id=paths["video_id"],
            overwrite=existing_output_policy in {"reuse", "overwrite"},
        )
        frames_action = "extracted and saved"
    else:
        frames_action = "reused existing saved frames"

    # Read the checkpoint start and end times.
    segments = read_segment_file(
        segment_path=segment_path,
        columns=segment_columns,
        read_options=segment_read_options,
    )

    # Match each frame timestamp to a checkpoint segment.
    labeled_frames = assign_checkpoint_labels(
        frames_metadata=frames_metadata,
        segments=segments,
        settings=label_settings,
    )

    # Make easy-to-view label folders when this setting is turned on.
    folder_report = {
        "created": 0,
        "reused": 0,
        "replaced": 0,
        "total": 0,
    }

    if label_folder_settings.enabled:
        labeled_frames, folder_report = organize_frames_by_label(
            labeled_frames=labeled_frames,
            label_folder=paths["frames_by_label"],
            settings=label_folder_settings,
            existing_file_policy=existing_output_policy,
            return_report=True,
        )

    labels_path = paths["labeled_frames"]

    labels_existed = labels_path.exists()

    if labels_existed and existing_output_policy == "error":
        raise FileExistsError(
            f"Labels already exist: {labels_path}."
        )

    # Save the final frame paths, timestamps, and labels in one CSV.
    labeled_frames.to_csv(labels_path, index=False)

    labels_action = (
        "updated from the segment file"
        if labels_existed
        else "created from the segment file"
    )

    if label_folder_settings.enabled:
        label_folders_action = (
            f"{folder_report['created']} created, "
            f"{folder_report['reused']} reused, "
            f"{folder_report['replaced']} replaced"
        )
    else:
        label_folders_action = "skipped because the setting is disabled"

    processing_report = {
        "video_id": paths["video_id"],
        "frames_action": frames_action,
        "frames_reason": frames_reason,
        "labels_action": labels_action,
        "label_folders_action": label_folders_action,
        "total_frames": len(labeled_frames),
    }

    if show_report:
        print_video_processing_report(processing_report)

    return {
        "paths": paths,
        "video_info": get_video_info(video_path),
        "settings": {
            "frames": frame_settings,
            "labels": label_settings,
            "segment_columns": segment_columns,
            "label_folders": label_folder_settings,
            "existing_output_policy": existing_output_policy,
        },
        "frames_metadata": frames_metadata,
        "segments": segments,
        "labeled_frames": labeled_frames,
        "checkpoint_frames": keep_checkpoint_frames(
            labeled_frames,
            background_label=label_settings.background_label,
        ),
        "label_summary": summarize_frame_labels(labeled_frames),
        "processing_report": processing_report,
    }


def create_labeled_frame_dataset_from_paths(*args, **kwargs):
    """Other name for create_labeled_frame_dataset."""
    return create_labeled_frame_dataset(*args, **kwargs)


def process_video_manifest(
    manifest,
    dataset_root,
    video_column="video_path",
    segment_column="segment_path",
    video_id_column=None,
    combined_metadata_name="all_frames_metadata.csv",
    combined_labels_name="all_labeled_frames.csv",
    ready_only=True,
    existing_output_policy="reuse",
    show_report=True,
    overwrite=None,
    **pipeline_settings,
):
    """Process several video and segment pairs with the same settings.

    The manifest can be a DataFrame or a CSV path. It needs one column for the
    video paths and one column for the matching segment paths.
    """
    if overwrite is not None:
        existing_output_policy = "overwrite" if overwrite else "error"

    validate_existing_output_policy(existing_output_policy)

    if isinstance(manifest, (str, Path)):
        manifest_data = pd.read_csv(manifest)
    else:
        manifest_data = manifest.copy()

    # Keep only videos that have a matching segment file.
    if ready_only and "is_labeled" in manifest_data.columns:
        manifest_data = manifest_data.loc[
            manifest_data["is_labeled"]
        ].copy()

    required_columns = [video_column, segment_column]
    missing_columns = [
        column
        for column in required_columns
        if column not in manifest_data.columns
    ]

    if missing_columns:
        raise ValueError(f"Manifest is missing: {missing_columns}")

    if manifest_data.empty:
        raise ValueError("No videos are ready to process.")

    results = {}

    # Run the same video pipeline for every ready video.
    for _, manifest_row in manifest_data.iterrows():
        video_path = Path(manifest_row[video_column])
        video_id = (
            str(manifest_row[video_id_column])
            if video_id_column is not None
            else video_path.stem
        )

        results[video_id] = create_labeled_frame_dataset(
            video_path=video_path,
            segment_path=manifest_row[segment_column],
            dataset_root=dataset_root,
            video_id=video_id,
            existing_output_policy=existing_output_policy,
            show_report=show_report,
            **pipeline_settings,
        )

    folders = create_rush_dataset_folders(dataset_root)

    # Join the separate video tables into project-wide CSV files.
    all_metadata = pd.concat(
        [result["frames_metadata"] for result in results.values()],
        ignore_index=True,
    )
    all_labels = pd.concat(
        [result["labeled_frames"] for result in results.values()],
        ignore_index=True,
    )

    combined_metadata_path = (
        folders["annotations"] / combined_metadata_name
    )
    combined_labels_path = (
        folders["annotations"] / combined_labels_name
    )

    combined_files_existed = (
        combined_metadata_path.exists() or combined_labels_path.exists()
    )

    for output_path in (combined_metadata_path, combined_labels_path):
        if output_path.exists() and existing_output_policy == "error":
            raise FileExistsError(
                f"Combined file already exists: {output_path}."
            )

    all_metadata.to_csv(combined_metadata_path, index=False)
    all_labels.to_csv(combined_labels_path, index=False)

    processing_report = pd.DataFrame(
        [result["processing_report"] for result in results.values()]
    )
    combined_files_action = (
        "updated combined CSV files"
        if combined_files_existed
        else "created combined CSV files"
    )

    if show_report:
        print(f"\nFinished: {combined_files_action}.")
        print(f"Videos processed: {len(results)}")
        print(f"Combined frame rows: {len(all_labels)}")

    return {
        "results_by_video": results,
        "all_frames_metadata": all_metadata,
        "all_labeled_frames": all_labels,
        "combined_metadata_path": combined_metadata_path,
        "combined_labels_path": combined_labels_path,
        "combined_files_action": combined_files_action,
        "processing_report": processing_report,
    }