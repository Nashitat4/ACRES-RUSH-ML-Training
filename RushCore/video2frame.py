# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path

import cv2
import pandas as pd


# ============================================================
# FOLDER SETUP
# ============================================================

def create_rush_video_folders(dataset_root, video_name):
    dataset_root = Path(dataset_root)
    video_folder = dataset_root / video_name

    folders = {
        "video_folder": video_folder,
        "inputs": video_folder / "inputs",
        "videos": video_folder / "inputs" / "videos",
        "original_videos": video_folder / "inputs" / "videos" / "original",
        "preprocessed_videos": video_folder / "inputs" / "videos" / "preprocessed",
        "segments": video_folder / "inputs" / "segments",
        "exports": video_folder / "inputs" / "exports",
        "processed": video_folder / "processed",
        "frames": video_folder / "processed" / "frames",
        "annotations": video_folder / "processed" / "annotations",
    }

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    return folders


# ============================================================
# PATH HELPERS
# ============================================================

def find_files_by_extension(folder, extensions):
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = []

    for extension in extensions:
        files.extend(folder.glob(f"*{extension}"))

    return sorted(files)


def find_one_file(folder, extensions):
    files = find_files_by_extension(folder, extensions)

    if len(files) == 0:
        raise FileNotFoundError(f"No matching file found in: {folder}")

    if len(files) > 1:
        print("Multiple files found. Using the first one:")
        for file in files:
            print(file.name)

    return files[0]


def show_path_status(path, name):
    path = Path(path)

    print(f"{name}: {path}")
    print(f"Exists: {path.exists()}")
    print()


def get_rush_video_paths(dataset_root, video_name, video_version="preprocessed"):
    folders = create_rush_video_folders(dataset_root, video_name)

    if video_version == "original":
        video_folder = folders["original_videos"]
    elif video_version == "preprocessed":
        video_folder = folders["preprocessed_videos"]
    else:
        raise ValueError("video_version must be 'original' or 'preprocessed'.")

    paths = {
        "video": find_one_file(video_folder, [".mp4", ".avi", ".mov"]),
        "segment": find_one_file(folders["segments"], [".csv"]),
        "export": find_one_file(folders["exports"], [".csv", ".xlsx"]),
        "frames": folders["frames"],
        "metadata": folders["annotations"] / "frames_metadata.csv",
        "labels": folders["annotations"] / "labeled_frames.csv",
    }

    return paths


# ============================================================
# VIDEO INFORMATION
# ============================================================

def open_video(video_path):
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    video_capture = cv2.VideoCapture(str(video_path))

    if not video_capture.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    return video_capture


def get_video_info(video_path):
    video_path = Path(video_path)
    video_capture = open_video(video_path)

    fps = video_capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_capture.release()

    duration_seconds = total_frames / fps if fps > 0 else 0

    return {
        "video_path": str(video_path),
        "file_name": video_path.name,
        "fps": fps,
        "frame_interval_seconds": 1 / fps if fps > 0 else None,
        "total_frames": total_frames,
        "duration_seconds": duration_seconds,
        "duration_minutes": duration_seconds / 60,
        "width": width,
        "height": height,
    }


# ============================================================
# FRAME EXTRACTION HELPERS
# ============================================================

def validate_frame_step(frame_step):
    if frame_step < 1:
        raise ValueError("frame_step must be 1 or greater.")


def create_frame_record(
    video_path,
    frame_number,
    saved_frame_number,
    timestamp_seconds,
    image_name,
    frame_step,
):
    return {
        "video_file": Path(video_path).name,
        "original_frame_number": frame_number,
        "saved_frame_number": saved_frame_number,
        "timestamp_seconds": timestamp_seconds,
        "image_name": image_name,
        "image_path": str(Path("frames") / image_name),
        "frame_step": frame_step,
    }


def save_frame_image(frame, image_path):
    saved = cv2.imwrite(str(image_path), frame)

    if not saved:
        raise IOError(f"Could not save frame image: {image_path}")


# ============================================================
# FRAME EXTRACTION
# ============================================================

def extract_frames(
    video_path,
    frames_folder,
    metadata_path=None,
    image_format="png",
    frame_step=1,
):
    video_path = Path(video_path)
    frames_folder = Path(frames_folder)

    validate_frame_step(frame_step)

    frames_folder.mkdir(parents=True, exist_ok=True)

    if metadata_path is None:
        metadata_path = frames_folder.parent / "annotations" / "frames_metadata.csv"
    else:
        metadata_path = Path(metadata_path)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    video_capture = open_video(video_path)

    fps = video_capture.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        video_capture.release()
        raise ValueError(f"Invalid FPS value found in video: {fps}")

    frame_records = []
    frame_number = 0
    saved_frame_number = 0

    while True:
        success, frame = video_capture.read()

        if not success:
            break

        if frame_number % frame_step == 0:
            timestamp_seconds = frame_number / fps
            image_name = f"frame_{saved_frame_number:06d}.{image_format}"
            image_path = frames_folder / image_name

            save_frame_image(frame, image_path)

            frame_records.append(
                create_frame_record(
                    video_path=video_path,
                    frame_number=frame_number,
                    saved_frame_number=saved_frame_number,
                    timestamp_seconds=timestamp_seconds,
                    image_name=image_name,
                    frame_step=frame_step,
                )
            )

            saved_frame_number += 1

        frame_number += 1

    video_capture.release()

    frames_metadata = pd.DataFrame(frame_records)
    frames_metadata.to_csv(metadata_path, index=False)

    return frames_metadata


# ============================================================
# FRAME PREVIEW
# ============================================================

def find_frame_at_timestamp(frames_metadata, timestamp_seconds):
    if frames_metadata.empty:
        raise ValueError("frames_metadata is empty.")

    if "timestamp_seconds" not in frames_metadata.columns:
        raise ValueError("frames_metadata must contain a 'timestamp_seconds' column.")

    closest_index = (
        frames_metadata["timestamp_seconds"]
        .sub(timestamp_seconds)
        .abs()
        .idxmin()
    )

    return frames_metadata.loc[closest_index]


def show_frame_at_timestamp(frames_metadata, timestamp_seconds, frames_folder):
    import matplotlib.pyplot as plt

    frames_folder = Path(frames_folder)

    frame_row = find_frame_at_timestamp(
        frames_metadata=frames_metadata,
        timestamp_seconds=timestamp_seconds,
    )

    image_path = frames_folder / frame_row["image_name"]

    if not image_path.exists():
        raise FileNotFoundError(f"Frame image not found: {image_path}")

    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(5, 7))
    plt.imshow(image)
    plt.axis("off")
    plt.title(
        f"Requested: {timestamp_seconds:.2f}s | "
        f"Closest: {frame_row['timestamp_seconds']:.2f}s | "
        f"Frame: {int(frame_row['original_frame_number'])}"
    )
    plt.show()

    return frame_row


def show_frame_at_percentage(frames_metadata, percentage, frames_folder):
    if frames_metadata.empty:
        raise ValueError("frames_metadata is empty.")

    if percentage < 0 or percentage > 100:
        raise ValueError("percentage must be between 0 and 100.")

    max_timestamp = frames_metadata["timestamp_seconds"].max()
    timestamp_seconds = (percentage / 100) * max_timestamp

    return show_frame_at_timestamp(
        frames_metadata=frames_metadata,
        timestamp_seconds=timestamp_seconds,
        frames_folder=frames_folder,
    )


# ============================================================
# SEGMENT FILE READING
# ============================================================

def read_segment_file(segment_path):
    segment_path = Path(segment_path)

    if not segment_path.exists():
        raise FileNotFoundError(f"Segment file not found: {segment_path}")

    segment_data = pd.read_csv(segment_path)

    validate_segment_columns(segment_data)

    segment_data = clean_segment_data(segment_data)

    return segment_data


def validate_segment_columns(segment_data):
    required_columns = [
        "Checkpoint",
        "Start Time (s)",
        "End Time (s)",
        "Duration (s)",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in segment_data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def clean_segment_data(segment_data):
    segment_data = segment_data.copy()

    segment_data = segment_data[
        pd.to_numeric(segment_data["Checkpoint"], errors="coerce").notna()
    ]

    segment_data = rename_segment_columns(segment_data)
    segment_data = convert_segment_columns_to_numeric(segment_data)

    segment_data["checkpoint"] = segment_data["checkpoint"].astype(int)

    segment_data = segment_data.sort_values("start_time_seconds").reset_index(drop=True)

    return segment_data


def rename_segment_columns(segment_data):
    return segment_data.rename(
        columns={
            "Checkpoint": "checkpoint",
            "Start Frame": "start_frame",
            "End Frame": "end_frame",
            "Start Time (s)": "start_time_seconds",
            "End Time (s)": "end_time_seconds",
            "Duration (s)": "duration_seconds",
            "Path Length (cm)": "path_length_cm",
            "Rotation (deg)": "rotation_degrees",
            "Motions": "motions",
        }
    )


def convert_segment_columns_to_numeric(segment_data):
    numeric_columns = [
        "checkpoint",
        "start_frame",
        "end_frame",
        "start_time_seconds",
        "end_time_seconds",
        "duration_seconds",
        "path_length_cm",
        "rotation_degrees",
        "motions",
    ]

    for column in numeric_columns:
        if column in segment_data.columns:
            segment_data[column] = pd.to_numeric(segment_data[column], errors="coerce")

    return segment_data


# ============================================================
# FRAME LABELING
# ============================================================

def validate_labeling_inputs(frames_metadata, segments):
    required_frame_columns = ["timestamp_seconds", "image_name", "image_path"]
    required_segment_columns = ["checkpoint", "start_time_seconds", "end_time_seconds"]

    missing_frame_columns = [
        column for column in required_frame_columns
        if column not in frames_metadata.columns
    ]

    missing_segment_columns = [
        column for column in required_segment_columns
        if column not in segments.columns
    ]

    if missing_frame_columns:
        raise ValueError(f"frames_metadata is missing columns: {missing_frame_columns}")

    if missing_segment_columns:
        raise ValueError(f"segments is missing columns: {missing_segment_columns}")


def create_empty_frame_labels(frames_metadata, background_label="No_Checkpoint"):
    labeled_frames = frames_metadata.copy()

    labeled_frames["checkpoint"] = pd.NA
    labeled_frames["label"] = background_label

    return labeled_frames


def get_segment_frame_mask(labeled_frames, start_time, end_time):
    return (
        (labeled_frames["timestamp_seconds"] >= start_time)
        & (labeled_frames["timestamp_seconds"] <= end_time)
    )


def apply_segment_label(labeled_frames, segment):
    checkpoint = int(segment["checkpoint"])
    start_time = segment["start_time_seconds"]
    end_time = segment["end_time_seconds"]

    mask = get_segment_frame_mask(
        labeled_frames=labeled_frames,
        start_time=start_time,
        end_time=end_time,
    )

    labeled_frames.loc[mask, "checkpoint"] = checkpoint
    labeled_frames.loc[mask, "label"] = f"Checkpoint_{checkpoint}"

    return labeled_frames


def assign_checkpoint_labels(
    frames_metadata,
    segments,
    output_path=None,
    background_label="No_Checkpoint",
):
    validate_labeling_inputs(frames_metadata, segments)

    labeled_frames = create_empty_frame_labels(
        frames_metadata=frames_metadata,
        background_label=background_label,
    )

    for _, segment in segments.iterrows():
        labeled_frames = apply_segment_label(
            labeled_frames=labeled_frames,
            segment=segment,
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        labeled_frames.to_csv(output_path, index=False)

    return labeled_frames


def keep_checkpoint_frames(labeled_frames, background_label="No_Checkpoint"):
    checkpoint_frames = labeled_frames[
        labeled_frames["label"] != background_label
    ].copy()

    checkpoint_frames = checkpoint_frames.reset_index(drop=True)

    return checkpoint_frames


# ============================================================
# FULL PIPELINE
# ============================================================

def create_labeled_frame_dataset(
    dataset_root,
    video_name,
    video_version="preprocessed",
    frame_step=1,
    background_label="No_Checkpoint",
):
    paths = get_rush_video_paths(
        dataset_root=dataset_root,
        video_name=video_name,
        video_version=video_version,
    )

    frames_metadata = extract_frames(
        video_path=paths["video"],
        frames_folder=paths["frames"],
        metadata_path=paths["metadata"],
        frame_step=frame_step,
    )

    segments = read_segment_file(paths["segment"])

    labeled_frames = assign_checkpoint_labels(
        frames_metadata=frames_metadata,
        segments=segments,
        output_path=paths["labels"],
        background_label=background_label,
    )

    return {
        "paths": paths,
        "frames_metadata": frames_metadata,
        "segments": segments,
        "labeled_frames": labeled_frames,
        "checkpoint_frames": keep_checkpoint_frames(labeled_frames, background_label),
    }