"""
youtube_api.py - Fetch comments from a YouTube video using YouTube Data API v3
"""

import re
import os
from typing import Optional
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# ── Config ────────────────────────────────────────────────────────────────────
# Set your API key here OR as an environment variable YOUTUBE_API_KEY
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "YOUR_API_KEY_HERE")


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract the YouTube video ID from various URL formats.
    Supports:
      - https://www.youtube.com/watch?v=VIDEO_ID
      - https://youtu.be/VIDEO_ID
      - https://youtube.com/shorts/VIDEO_ID
    """
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})",   # standard & short URLs
        r"shorts\/([0-9A-Za-z_-]{11})",     # Shorts
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_comments(video_url: str, max_comments: int = 100) -> dict:
    """
    Fetch top-level comments from a YouTube video.

    Args:
        video_url:    Full YouTube video URL
        max_comments: Maximum number of comments to retrieve (default 100)

    Returns:
        {
          "video_id":    str,
          "comments":    [str, ...],
          "total_fetched": int,
          "error":       str | None
        }
    """
    # Validate API key
    if YOUTUBE_API_KEY in ("", "YOUR_API_KEY_HERE"):
        return {
            "video_id": None,
            "comments": [],
            "total_fetched": 0,
            "error": (
                "YouTube API key not set. "
                "Add your key to backend/youtube_api.py (YOUTUBE_API_KEY) "
                "or set the YOUTUBE_API_KEY environment variable."
            ),
        }

    # Extract video ID
    video_id = extract_video_id(video_url)
    if not video_id:
        return {
            "video_id": None,
            "comments": [],
            "total_fetched": 0,
            "error": "Invalid YouTube URL. Could not extract video ID.",
        }

    comments = []
    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        next_page_token = None

        while len(comments) < max_comments:
            batch_size = min(100, max_comments - len(comments))  # API max is 100

            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=batch_size,
                pageToken=next_page_token,
                textFormat="plainText",
                order="relevance",
            )
            response = request.execute()

            for item in response.get("items", []):
                text = (
                    item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                ).strip()
                if text:
                    comments.append(text)

            next_page_token = response.get("nextPageToken")
            if not next_page_token or len(comments) >= max_comments:
                break

    except HttpError as e:
        error_msg = f"YouTube API error: {e.resp.status} – {e._get_reason()}"
        if e.resp.status == 403:
            error_msg += (
                "\n\nPossible causes:\n"
                "• Comments are disabled on this video\n"
                "• API key quota exceeded\n"
                "• API key missing YouTube Data API v3 access"
            )
        elif e.resp.status == 404:
            error_msg = "Video not found. Check the URL."
        return {
            "video_id": video_id,
            "comments": comments,
            "total_fetched": len(comments),
            "error": error_msg,
        }
    except Exception as e:
        return {
            "video_id": video_id,
            "comments": comments,
            "total_fetched": len(comments),
            "error": f"Unexpected error: {str(e)}",
        }

    return {
        "video_id":      video_id,
        "comments":      comments[:max_comments],
        "total_fetched": len(comments[:max_comments]),
        "error":         None,
    }