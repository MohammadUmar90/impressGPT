import instaloader
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def download_influencer_reels(profile_handle, since_date):
    """
    Downloads reels from a profile created after a certain date.
    """
    L = instaloader.Instaloader(
        download_pictures=False,
        download_videos=True,
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,
        save_metadata=False,
        dirname_pattern="raw_videos"
    )

    # Optional login if credentials are provided
    user = os.getenv("INSTAGRAM_USER")
    password = os.getenv("INSTAGRAM_PASSWORD")
    if user and password:
        try:
            print(f"Logging in as {user}...")
            L.login(user, password)
        except Exception as e:
            print(f"Login failed: {e}. Proceeding without login...")

    try:
        profile = instaloader.Profile.from_username(L.context, profile_handle)
        print(f"Fetching reels for {profile_handle}...")

        for post in profile.get_posts():
            if post.typename != 'GraphVideo':
                continue
            
            if post.date < since_date:
                print(f"Reached posts before {since_date}. Stopping.")
                break

            print(f"Downloading reel from {post.date}: {post.shortcode}")
            L.download_post(post, target="raw_videos")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Date limit: 31 May 2025
    CUTOFF_DATE = datetime(2025, 5, 31)
    download_influencer_reels("riyahsamnani", CUTOFF_DATE)
