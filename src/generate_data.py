from multiprocessing import Queue

import torch
from vllm import LLM
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)

from .downloader import download_videos
from .labeler import label_segments, segment_video

device = "cuda"
url = "https://www.youtube.com/watch?v=_TjxwUTBwx0"

if __name__ == "__main__":
    pipeline = WiLorHandPose3dEstimationPipeline(
        device=device,
        dtype=torch.float16,
        verbose=False,
    )
    print("Downloading video...")

    qwen3_8b_vl = LLM(
        model="Qwen/Qwen3-VL-8B-Instruct-FP8",
        trust_remote_code=True,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=4,
        max_model_len=177392,
        kv_cache_dtype="fp8",
        calculate_kv_scales=False,
        seed=42,
    )

    queue = Queue()
    download_videos([url], output_dir="./data", queue=queue)
    while True:
        video_path = queue.get()
        print(f"Processing video: {video_path}")
        if video_path is None:
            break
        video_path, cuts = segment_video(video_path)
        labels = label_segments(video_path, cuts, pipeline, qwen3_8b_vl)
        print(labels)
