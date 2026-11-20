"""Download real (human-drawn) anime images from the Danbooru mirror on Hugging Face.

The dataset is split into ~1000 tar packages (7-8 GB each), far too many to fetch at once.
Run this script, look at the printed list, then type the number of ONE package to download.

Usage:
    python data_pipeline/download_real.py

Before downloading, the script prints direct links. You can paste them into IDM (or any
multi-connection downloader) instead: press Ctrl+C here and save the files to the printed paths.

Notes:
    - The dataset is not gated, so no login is required.
    - Downloads go to a ".part" file first; an interrupted download resumes on the next run.
"""
import shutil
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url
from tqdm import tqdm

# ================== Constants ==================
REPO_ID = "deepghs/danbooru2024-sfw"
REPO_TYPE = "dataset"
PACKAGE_DIR_IN_REPO = "images"  # tar packages live under images/ in the repo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "real_images"  # local target folder

BYTES_PER_GB = 1024 ** 3
CHUNK_SIZE = 8 * 1024 * 1024  # bytes read per loop while streaming
REQUEST_TIMEOUT = 60  # seconds without data before giving up
PART_SUFFIX = ".part"  # suffix of unfinished downloads


def format_size(num_bytes):
    """Return a human-readable size string in GB."""
    size_in_gb = num_bytes / BYTES_PER_GB
    return f"{size_in_gb:.2f} GB"


def list_packages():
    """Query the repo and return every tar package with its size.

    Returns:
        list[dict]: each item has "name" (e.g. "0042"), "tar_path", "index_path" and "size" (bytes).
    """
    api = HfApi()
    entries = api.list_repo_tree(REPO_ID, path_in_repo=PACKAGE_DIR_IN_REPO, repo_type=REPO_TYPE)

    packages = []
    for entry in entries:
        # Only tar files are packages; each tar has a small .json index next to it
        if not entry.path.endswith(".tar"):
            continue
        name = Path(entry.path).stem
        package = {
            "name": name,
            "tar_path": entry.path,
            "index_path": f"{PACKAGE_DIR_IN_REPO}/{name}.json",
            "size": entry.size,
        }
        packages.append(package)

    packages.sort(key=get_package_name)
    return packages


def get_package_name(package):
    """Sort key: the package name."""
    return package["name"]


def get_part_path(target_path):
    """Return the temporary path used while target_path is still downloading."""
    return target_path.with_name(target_path.name + PART_SUFFIX)


def get_local_status(package):
    """Return "downloaded", "partial" or "" for a package on the local disk."""
    local_tar = DOWNLOAD_DIR / package["tar_path"]
    if local_tar.exists():
        return "downloaded"
    if get_part_path(local_tar).exists():
        return "partial"
    return ""


def print_packages(packages):
    """Print the package list with sizes and local download status."""
    total_size = 0
    print(f"{'No.':>5}  {'Package':<16}  {'Size':>10}  Status")
    for package in packages:
        total_size = total_size + package["size"]
        status = get_local_status(package)
        print(f"{int(package['name']):>5}  {package['tar_path']:<16}  {format_size(package['size']):>10}  {status}")

    print(f"\nTotal: {len(packages)} packages, {format_size(total_size)}")


def stream_download(url, target_path):
    """Download url to target_path with a progress bar, resuming from a .part file if present.

    Args:
        url (str): direct download link.
        target_path (Path): final location of the file.
    """
    if target_path.exists():
        print(f"Already exists, skipped: {target_path}")
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = get_part_path(target_path)

    # Resume from the bytes already on disk
    downloaded_bytes = 0
    if part_path.exists():
        downloaded_bytes = part_path.stat().st_size

    headers = {}
    if downloaded_bytes > 0:
        headers["Range"] = f"bytes={downloaded_bytes}-"
        print(f"Resuming from {format_size(downloaded_bytes)}")

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        # 206 means the server honoured the Range header; otherwise start over
        write_mode = "ab"
        if downloaded_bytes > 0 and response.status != 206:
            print("Server ignored the resume request, restarting from 0")
            downloaded_bytes = 0
            write_mode = "wb"
        if downloaded_bytes == 0:
            write_mode = "wb"

        total_bytes = downloaded_bytes + int(response.headers["Content-Length"])

        with part_path.open(write_mode) as part_file:
            # unit_scale + unit_divisor show sizes and speed as KB/MB/GB per second, plus ETA
            progress_bar = tqdm(
                total=total_bytes,
                initial=downloaded_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=target_path.name,
            )
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                part_file.write(chunk)
                progress_bar.update(len(chunk))
            progress_bar.close()

    part_path.rename(target_path)
    print(f"Saved: {target_path}")


def download_package(package):
    """Print the direct links of one package, then download its .json index and tar file.

    Args:
        package (dict): one item returned by list_packages().
    """
    index_url = hf_hub_url(REPO_ID, package["index_path"], repo_type=REPO_TYPE)
    tar_url = hf_hub_url(REPO_ID, package["tar_path"], repo_type=REPO_TYPE)
    index_target = DOWNLOAD_DIR / package["index_path"]
    tar_target = DOWNLOAD_DIR / package["tar_path"]

    print("\nDirect links (paste into IDM if you prefer; press Ctrl+C here first):")
    print(f"  {index_url}\n    -> save as {index_target}")
    print(f"  {tar_url}\n    -> save as {tar_target}\n")

    # Abort early if the disk cannot hold the package
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(DOWNLOAD_DIR).free
    print(f"Package size: {format_size(package['size'])}, free disk space: {format_size(free_bytes)}")
    if free_bytes < package["size"]:
        print("Not enough disk space, download aborted.")
        return

    stream_download(index_url, index_target)
    stream_download(tar_url, tar_target)


def find_package(packages, user_input):
    """Return the package whose number matches user_input (e.g. "42" or "0042"), or None."""
    if not user_input.isdigit():
        return None
    wanted_number = int(user_input)
    for package in packages:
        if int(package["name"]) == wanted_number:
            return package
    return None


def main():
    """List all packages, let the user pick exactly one, then download it."""
    print(f"Querying {REPO_ID} ...")
    packages = list_packages()
    print_packages(packages)

    user_input = input("\nEnter the number of ONE package to download: ").strip()
    package = find_package(packages, user_input)
    if package is None:
        print(f"No package numbered '{user_input}', nothing downloaded.")
        return

    download_package(package)


if __name__ == "__main__":
    main()
