# DVC remote: the versioned data and model artefacts (catalogue, ratings, scene index, recommenders).
# CI pulls the serving artefacts from here to build the API image.
resource "aws_s3_bucket" "dvc" {
  bucket = "${var.project}-dvc-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "dvc" {
  bucket                  = aws_s3_bucket.dvc.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "dvc" {
  bucket = aws_s3_bucket.dvc.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "dvc" {
  bucket = aws_s3_bucket.dvc.id
  rule {
    id     = "expire-overwritten-objects"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}
