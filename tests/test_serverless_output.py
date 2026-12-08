from __future__ import annotations

from comfy_gen import serverless


def test_media_type_from_signed_video_url_ignores_query_string():
    assert serverless._media_type_from_url(
        "https://example.com/outputs/sample.mp4?X-Amz-Signature=abc"
    ) == "video"


def test_media_type_defaults_to_image_for_unknown_url():
    assert serverless._media_type_from_url("https://example.com/outputs/sample") == "image"
