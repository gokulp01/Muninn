import os
import numpy as np
import imageio

def _make_dir(filename):
    folder = os.path.dirname(filename)
    if folder and not os.path.exists(folder):
        os.makedirs(folder)

def save_video(filename, video_frames, fps=60, video_format='mp4'):
    assert fps == int(fps), fps
    _make_dir(filename)
    frames = np.asarray(video_frames).astype(np.uint8)
    imageio.mimwrite(
        filename,
        frames,
        fps=int(fps),
        format='FFMPEG',
        codec='libx264',
        output_params=['-pix_fmt', 'yuv420p'],
    )

def save_videos(filename, *video_frames, axis=1, **kwargs):
    video_frames = np.concatenate(video_frames, axis=axis)
    save_video(filename, video_frames, **kwargs)
