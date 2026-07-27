#!/usr/bin/env python3
"""
Murf AI Video Dubbing - English to Brazilian Portuguese (pt-BR)

This script uses the Murf Dub Automation API to dub video/audio files
from English to Brazilian Portuguese.

Usage:
    python dub_video.py <video_file_or_url> [options]

Environment:
    MURFDUB_API_KEY - Your Murf Dub API key (generate at https://murf.ai)
"""

import argparse
import os
import sys
import time
from pathlib import Path

try:
    from murf import MurfDub
except ImportError:
    print("Error: 'murf' package not installed. Run: pip install murf")
    sys.exit(1)


TARGET_LOCALE = "pt_BR"
SOURCE_LOCALE = "en_US"
DEFAULT_PRIORITY = "LOW"
POLL_INTERVAL_SECONDS = 15
MAX_POLL_ATTEMPTS = 240  # 240 * 15s = 60 minutes max wait


def create_client(api_key: str | None = None) -> MurfDub:
    """Create a MurfDub client using the provided or environment API key."""
    key = api_key or os.environ.get("MURFDUB_API_KEY")
    if not key:
        print("Error: API key not provided.")
        print("Set MURFDUB_API_KEY environment variable or use --api-key flag.")
        print("Generate your key at: https://dub.murf.ai (Dub API key is separate from TTS API key)")
        sys.exit(1)
    return MurfDub(api_key=key)


def create_dubbing_job(
    client: MurfDub,
    file_path: str | None = None,
    file_url: str | None = None,
    file_name: str | None = None,
    priority: str = DEFAULT_PRIORITY,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> dict:
    """
    Create a dubbing job on Murf AI.

    Args:
        client: MurfDub client instance
        file_path: Local path to the video/audio file
        file_url: Public URL of the video/audio file
        file_name: Display name for the file
        priority: Job priority (LOW, NORMAL, HIGH)
        webhook_url: Optional webhook URL for completion notification
        webhook_secret: Optional secret for webhook HMAC validation

    Returns:
        API response dict with job_id and metadata
    """
    kwargs = {
        "target_locales": [TARGET_LOCALE],
        "priority": priority,
    }

    if file_name:
        kwargs["file_name"] = file_name

    if file_path:
        path = Path(file_path)
        if not path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)
        if not file_name:
            kwargs["file_name"] = path.name
        kwargs["file"] = open(path, "rb")
    elif file_url:
        kwargs["file_url"] = file_url
        if not file_name:
            kwargs["file_name"] = file_url.split("/")[-1].split("?")[0] or "video"
    else:
        print("Error: Provide either a file path or a file URL.")
        sys.exit(1)

    if webhook_url:
        kwargs["webhook_url"] = webhook_url
    if webhook_secret:
        kwargs["webhook_secret"] = webhook_secret

    print(f"Creating dubbing job...")
    print(f"  Source: {file_path or file_url}")
    print(f"  Target language: Portuguese (Brazil) [{TARGET_LOCALE}]")
    print(f"  Priority: {priority}")

    response = client.dubbing.jobs.create(**kwargs)

    # Close the file handle if we opened one
    if "file" in kwargs:
        kwargs["file"].close()

    return response


def poll_job_status(client: MurfDub, job_id: str) -> dict:
    """
    Poll the job status until completion or failure.

    Args:
        client: MurfDub client instance
        job_id: The job ID to monitor

    Returns:
        Final status response dict
    """
    print(f"\nMonitoring job: {job_id}")
    print(f"Polling every {POLL_INTERVAL_SECONDS}s (max {MAX_POLL_ATTEMPTS * POLL_INTERVAL_SECONDS // 60} min)...")
    print()

    for attempt in range(1, MAX_POLL_ATTEMPTS + 1):
        status_response = client.dubbing.jobs.get_status(job_id=job_id)

        status = status_response.get("status", "UNKNOWN") if isinstance(status_response, dict) else getattr(status_response, "status", "UNKNOWN")

        elapsed = attempt * POLL_INTERVAL_SECONDS
        minutes = elapsed // 60
        seconds = elapsed % 60
        print(f"  [{minutes:02d}:{seconds:02d}] Status: {status}", end="\r")

        if status in ("COMPLETED", "PARTIALLY_COMPLETED"):
            print(f"\n  Job completed! Status: {status}")
            return status_response if isinstance(status_response, dict) else vars(status_response) if hasattr(status_response, "__dict__") else {"status": status}

        if status == "FAILED":
            print(f"\n  Job failed!")
            failure_reason = (
                status_response.get("failure_reason", "Unknown")
                if isinstance(status_response, dict)
                else getattr(status_response, "failure_reason", "Unknown")
            )
            print(f"  Reason: {failure_reason}")
            return status_response if isinstance(status_response, dict) else vars(status_response) if hasattr(status_response, "__dict__") else {"status": status}

        time.sleep(POLL_INTERVAL_SECONDS)

    print(f"\n  Timeout: Job did not complete within {MAX_POLL_ATTEMPTS * POLL_INTERVAL_SECONDS // 60} minutes.")
    print(f"  You can check status later with: python dub_video.py --status {job_id}")
    return {"status": "TIMEOUT", "job_id": job_id}


def download_dubbed_file(download_url: str, output_path: str) -> str:
    """
    Download the dubbed file from the provided URL.

    Args:
        download_url: URL to download the dubbed file
        output_path: Local path to save the file

    Returns:
        Path to the downloaded file
    """
    import urllib.request

    print(f"  Downloading to: {output_path}")
    urllib.request.urlretrieve(download_url, output_path)
    file_size = os.path.getsize(output_path)
    print(f"  Download complete ({file_size / (1024 * 1024):.1f} MB)")
    return output_path


def handle_completed_job(status_response: dict, output_dir: str | None = None) -> list[str]:
    """
    Process a completed job response and download files.

    Args:
        status_response: The job status response
        output_dir: Directory to save downloaded files

    Returns:
        List of downloaded file paths
    """
    download_details = (
        status_response.get("download_details", [])
        if isinstance(status_response, dict)
        else getattr(status_response, "download_details", [])
    )

    if not download_details:
        print("  No download details available.")
        return []

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = "."

    downloaded_files = []

    for detail in download_details:
        if isinstance(detail, dict):
            locale = detail.get("locale", "unknown")
            locale_status = detail.get("status", "UNKNOWN")
            download_url = detail.get("download_url")
            srt_url = detail.get("download_srt_url")
        else:
            locale = getattr(detail, "locale", "unknown")
            locale_status = getattr(detail, "status", "UNKNOWN")
            download_url = getattr(detail, "download_url", None)
            srt_url = getattr(detail, "download_srt_url", None)

        print(f"\n  Locale: {locale} | Status: {locale_status}")

        if locale_status != "COMPLETED":
            error_msg = detail.get("error_message", "") if isinstance(detail, dict) else getattr(detail, "error_message", "")
            if error_msg:
                print(f"  Error: {error_msg}")
            continue

        if download_url:
            video_filename = f"dubbed_{locale}.mp4"
            video_path = os.path.join(output_dir, video_filename)
            download_dubbed_file(download_url, video_path)
            downloaded_files.append(video_path)

        if srt_url:
            srt_filename = f"dubbed_{locale}.srt"
            srt_path = os.path.join(output_dir, srt_filename)
            print(f"  Downloading subtitles to: {srt_path}")
            import urllib.request
            urllib.request.urlretrieve(srt_url, srt_path)
            downloaded_files.append(srt_path)

    # Print credits info
    credits_used = (
        status_response.get("credits_used")
        if isinstance(status_response, dict)
        else getattr(status_response, "credits_used", None)
    )
    credits_remaining = (
        status_response.get("credits_remaining")
        if isinstance(status_response, dict)
        else getattr(status_response, "credits_remaining", None)
    )

    if credits_used is not None:
        print(f"\n  Credits used: {credits_used}")
    if credits_remaining is not None:
        print(f"  Credits remaining: {credits_remaining}")

    return downloaded_files


def check_status_only(client: MurfDub, job_id: str) -> None:
    """Check and display the status of an existing job."""
    print(f"Checking status for job: {job_id}")
    status_response = client.dubbing.jobs.get_status(job_id=job_id)

    if isinstance(status_response, dict):
        status = status_response.get("status", "UNKNOWN")
    else:
        status = getattr(status_response, "status", "UNKNOWN")

    print(f"  Status: {status}")

    if status in ("COMPLETED", "PARTIALLY_COMPLETED"):
        handle_completed_job(status_response)
    elif status == "FAILED":
        failure_reason = (
            status_response.get("failure_reason", "Unknown")
            if isinstance(status_response, dict)
            else getattr(status_response, "failure_reason", "Unknown")
        )
        print(f"  Failure reason: {failure_reason}")
    else:
        print("  Job is still processing. Check again later.")


def main():
    parser = argparse.ArgumentParser(
        description="Dub video/audio from English to Brazilian Portuguese using Murf AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dub a local video file
  python dub_video.py video.mp4

  # Dub from a public URL
  python dub_video.py --url https://example.com/video.mp4

  # Dub with high priority and save to specific folder
  python dub_video.py video.mp4 --priority HIGH --output ./dubbed

  # Check status of an existing job
  python dub_video.py --status JOB_ID_HERE

  # Use webhook for async notification
  python dub_video.py video.mp4 --webhook-url https://myserver.com/webhook
        """,
    )

    parser.add_argument(
        "file",
        nargs="?",
        help="Path to the local video/audio file to dub",
    )
    parser.add_argument(
        "--url",
        help="Public URL of the video/audio file (alternative to local file)",
    )
    parser.add_argument(
        "--api-key",
        help="Murf Dub API key (or set MURFDUB_API_KEY env var)",
    )
    parser.add_argument(
        "--priority",
        choices=["LOW", "NORMAL", "HIGH"],
        default=DEFAULT_PRIORITY,
        help=f"Job priority (default: {DEFAULT_PRIORITY})",
    )
    parser.add_argument(
        "--output", "-o",
        default="./output",
        help="Output directory for dubbed files (default: ./output)",
    )
    parser.add_argument(
        "--name",
        help="Custom display name for the file",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Don't wait for completion; just create the job and exit",
    )
    parser.add_argument(
        "--status",
        metavar="JOB_ID",
        help="Check the status of an existing job (and download if complete)",
    )
    parser.add_argument(
        "--webhook-url",
        help="Webhook URL for job completion notification",
    )
    parser.add_argument(
        "--webhook-secret",
        help="Secret for webhook HMAC validation",
    )

    args = parser.parse_args()

    # Status check mode
    if args.status:
        client = create_client(args.api_key)
        check_status_only(client, args.status)
        return

    # Validate input
    if not args.file and not args.url:
        parser.error("Provide a video file path or --url")

    # Create client
    client = create_client(args.api_key)

    # Create dubbing job
    response = create_dubbing_job(
        client=client,
        file_path=args.file,
        file_url=args.url,
        file_name=args.name,
        priority=args.priority,
        webhook_url=args.webhook_url,
        webhook_secret=args.webhook_secret,
    )

    # Extract job_id
    if isinstance(response, dict):
        job_id = response.get("job_id")
    else:
        job_id = getattr(response, "job_id", None)

    if not job_id:
        print("Error: No job_id returned from API.")
        print(f"Response: {response}")
        sys.exit(1)

    print(f"\n  Job ID: {job_id}")

    # Handle warning if present
    warning = response.get("warning") if isinstance(response, dict) else getattr(response, "warning", None)
    if warning:
        print(f"  Warning: {warning}")

    # If no-wait, just print the job ID and exit
    if args.no_wait:
        print(f"\n  Job created. Check status later with:")
        print(f"    python dub_video.py --status {job_id}")
        return

    # Poll until completion
    status_response = poll_job_status(client, job_id)

    status = status_response.get("status", "UNKNOWN") if isinstance(status_response, dict) else getattr(status_response, "status", "UNKNOWN")

    if status in ("COMPLETED", "PARTIALLY_COMPLETED"):
        downloaded = handle_completed_job(status_response, output_dir=args.output)
        if downloaded:
            print(f"\n  Done! Files saved to: {args.output}/")
            for f in downloaded:
                print(f"    - {f}")
        else:
            print("\n  Job completed but no files were downloaded.")
    elif status == "FAILED":
        sys.exit(1)


if __name__ == "__main__":
    main()
