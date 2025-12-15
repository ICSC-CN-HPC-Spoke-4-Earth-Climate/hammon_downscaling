import argparse
import boto3
import os

from glob import glob
from tqdm import tqdm

# Parse command line arguments


def upload_files(
    file_pattern: str, s3_config: dict[str, str], verbosity: int = 0
) -> None:
    # Initialize S3 client
    s3 = boto3.client(
        "s3",
        endpoint_url=s3_config["endpoint"],
        aws_access_key_id=s3_config["access_key"],
        aws_secret_access_key=s3_config["secret_key"],
    )

    # List all buckets
    files = sorted(glob(file_pattern))
    if verbosity == 1:
        # Show progress bar
        files = tqdm(files, unit="file", desc="Uploading files")

    for file in files:
        filename = os.path.basename(file)
        if verbosity > 1:
            print(f"Uploading {filename}...")
        try:
            s3.upload_file(
                file, s3_config["bucket_name"], f"{s3_config['prefix_path']}/{filename}" if s3_config['prefix_path'] != "" else filename
            )
        except Exception as e:
            print(f"Error uploading {filename}: {e}")
        else:
            if verbosity > 1:
                print(f"Finished uploading {filename}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S3 upload script")
    parser.add_argument("--endpoint", required=True, help="S3 endpoint URL")
    parser.add_argument("--access-key", required=True, help="AWS access key ID")
    parser.add_argument("--secret-key", required=True, help="AWS secret access key")
    parser.add_argument(
        "--prefix-path",
        required=True,
        help="Prefix path in the bucket, e.g., 'folder/subfolder'. Leave empty for root.",
    )
    parser.add_argument(
        "-f", "--file-pattern", required=True, help="File pattern to upload"
    )
    parser.add_argument("--bucket-name", required=True, help="S3 bucket name")
    parser.add_argument("-v", "--verbosity", default=0, help="Level of verbosity")
    args = parser.parse_args()
    upload_files(
        args.file_pattern,
        {
            "endpoint": args.endpoint,
            "access_key": args.access_key,
            "secret_key": args.secret_key,
            "bucket_name": args.bucket_name,
            "prefix_path": args.prefix_path,
        },
        verbosity=int(args.verbosity),
    )
