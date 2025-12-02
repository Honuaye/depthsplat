import argparse
import ffmpeg

def merge_videos_horizontal(in_video_paths: list, out_video_path: str):
    if len(in_video_paths) < 2:
        raise ValueError("At least two video paths are required for merging.")
    inputs = [ffmpeg.input(path) for path in in_video_paths]
    merged_video = ffmpeg.filter(inputs, "hstack", inputs=len(inputs))
    output = ffmpeg.output(merged_video, out_video_path)
    ffmpeg.run(output, overwrite_output=True, quiet=True)

def merge_videos_vertical(in_video_paths: list, out_video_path: str):
    if len(in_video_paths) < 2:
        raise ValueError("At least two video paths are required for merging.")
    inputs = [ffmpeg.input(path) for path in in_video_paths]
    merged_video = ffmpeg.filter(inputs, "vstack", inputs=len(inputs))
    output = ffmpeg.output(merged_video, out_video_path)
    ffmpeg.run(output, overwrite_output=True, quiet=True)

def parse_args():
    """python scripts/video_concat.py a.mp4 b.mp4 c.mp4 -o out.mp4"""
    parser = argparse.ArgumentParser()
    parser.add_argument("input_videos", nargs="+", help="Input video paths")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output video path")
    parser.add_argument("--vertical", action="store_true", help="Merge videos vertically instead of horizontally")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.vertical:
        merge_videos_vertical(args.input_videos, args.output)
    else:
        merge_videos_horizontal(args.input_videos, args.output)

