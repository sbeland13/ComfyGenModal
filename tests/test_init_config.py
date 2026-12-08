from __future__ import annotations

import argparse

import pytest

from comfy_gen import init


def test_collect_storage_config_uses_existing_config_non_interactive():
    args = argparse.Namespace(
        s3_access_key=None,
        s3_secret_key=None,
        s3_bucket=None,
        s3_region=None,
        s3_endpoint_url=None,
    )
    cfg = {
        "aws_access_key_id": "access",
        "aws_secret_access_key": "secret",
        "s3_bucket": "bucket",
        "s3_region": "auto",
        "s3_endpoint_url": "https://example.r2.cloudflarestorage.com",
    }

    assert init._collect_storage_config(args, non_interactive=True, existing_config=cfg) == cfg


def test_collect_storage_config_requires_complete_storage_config(monkeypatch):
    args = argparse.Namespace(
        s3_access_key=None,
        s3_secret_key=None,
        s3_bucket=None,
        s3_region=None,
        s3_endpoint_url=None,
    )

    with pytest.raises(SystemExit):
        init._collect_storage_config(
            args,
            non_interactive=True,
            existing_config={"aws_access_key_id": "access", "aws_secret_access_key": "secret"},
        )


def test_collect_storage_config_cli_region_overrides_existing_config_only_when_provided():
    args = argparse.Namespace(
        s3_access_key=None,
        s3_secret_key=None,
        s3_bucket=None,
        s3_region=None,
        s3_endpoint_url=None,
    )
    cfg = {
        "aws_access_key_id": "access",
        "aws_secret_access_key": "secret",
        "s3_bucket": "bucket",
        "s3_region": "auto",
        "s3_endpoint_url": "https://example.r2.cloudflarestorage.com",
    }

    assert init._collect_storage_config(args, non_interactive=True, existing_config=cfg)["s3_region"] == "auto"

    args.s3_region = "us-east-1"

    assert init._collect_storage_config(args, non_interactive=True, existing_config=cfg)["s3_region"] == "us-east-1"


def test_collect_storage_config_error_mentions_env_and_dotenv(capsys):
    args = argparse.Namespace(
        s3_access_key=None,
        s3_secret_key=None,
        s3_bucket=None,
        s3_region=None,
        s3_endpoint_url=None,
    )

    with pytest.raises(SystemExit):
        init._collect_storage_config(args, non_interactive=True, existing_config={})

    out = capsys.readouterr().out
    assert "AWS_ACCESS_KEY_ID" in out
    assert "AWS_SECRET_ACCESS_KEY" in out
    assert "S3_BUCKET" in out
    assert ".env" in out


def test_secret_env_includes_optional_model_download_tokens():
    s3_config = {
        "aws_access_key_id": "access",
        "aws_secret_access_key": "secret",
        "s3_bucket": "bucket",
        "s3_region": "auto",
        "s3_endpoint_url": "https://example.r2.cloudflarestorage.com",
    }

    env = init._secret_env(s3_config, civitai_token="civitai", hf_token="hf")

    assert env["CIVITAI_TOKEN"] == "civitai"
    assert env["HF_TOKEN"] == "hf"
    assert env["HUGGINGFACE_HUB_TOKEN"] == "hf"
    assert env["HUGGING_FACE_HUB_TOKEN"] == "hf"
    assert env["COMFY_GEN_HF_TOKEN"] == "hf"
