from multiprocessing import Queue
from pathlib import Path
from typing import Dict, List

import yt_dlp

YDL_OPTS: Dict[str, str | Dict[str, str]] = {
    "merge_output_format": "mp4",
    "format": "bv*[vcodec^=avc1]+ba[ext=m4a]/b[vcodec^=avc1]/best",
}


def download_videos(urls: List[str], queue: Queue, output_dir: str = "./data") -> None:
    YDL_OPTS["outtmpl"] = {"default": "%(id)s.%(ext)s"}
    YDL_OPTS["paths"] = {"home": str(Path(output_dir).resolve())}
    for url in urls:
        with yt_dlp.YoutubeDL(YDL_OPTS) as ydl:  # pyright: ignore
            info = ydl.extract_info(url, download=True)
            # output_path = info["requested_downloads"][0]["filepath"]  # pyright: ignore
            output_path_str = ydl.prepare_filename(info)
            output_path = Path(output_dir) / Path(output_path_str).name
            queue.put(str(output_path.resolve()))
    queue.put(None)
