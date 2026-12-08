from __future__ import annotations

import pytest

from comfy_gen import storage


def test_upload_s3_missing_credentials_mentions_env_and_dotenv(tmp_path):
    path = tmp_path / "input.png"
    path.write_bytes(b"png")

    with pytest.raises(ValueError) as exc_info:
        storage._upload_s3(str(path), {"s3_bucket": "bucket"})

    message = str(exc_info.value)
    assert "AWS_ACCESS_KEY_ID" in message
    assert "AWS_SECRET_ACCESS_KEY" in message
    assert ".env" in message


def test_upload_s3_missing_bucket_mentions_env_and_dotenv(tmp_path):
    path = tmp_path / "input.png"
    path.write_bytes(b"png")

    with pytest.raises(ValueError) as exc_info:
        storage._upload_s3(
            str(path),
            {
                "aws_access_key_id": "access",
                "aws_secret_access_key": "secret",
            },
        )

    message = str(exc_info.value)
    assert "S3_BUCKET" in message
    assert ".env" in message
