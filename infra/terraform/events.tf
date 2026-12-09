# M7 online loop: the API writes visitor events to S3 as gzipped JSON lines (Firehose's layout; this account's
# organization denies Firehose); Feast keeps each visitor's recent activity in DynamoDB.

resource "aws_s3_bucket" "events" {
  bucket = "${var.project}-events-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "events" {
  bucket                  = aws_s3_bucket.events.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "events" {
  bucket = aws_s3_bucket.events.id
  rule {
    id     = "expire-old-events"
    status = "Enabled"
    filter {
      prefix = "events/"
    }
    expiration {
      days = var.events_retention_days
    }
  }
  rule {
    id     = "expire-delivery-errors"
    status = "Enabled"
    filter {
      prefix = "errors/"
    }
    expiration {
      days = 14
    }
  }
}

# Feast's online store. Feast finds the table already there and skips creating it.
resource "aws_dynamodb_table" "visitor_activity" {
  name         = "${var.project}.visitor_activity"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "entity_id"

  attribute {
    name = "entity_id"
    type = "S"
  }
}

locals {
  feast_registry_key = "feast/registry.db"
  feast_registry_uri = "s3://${aws_s3_bucket.events.id}/${local.feast_registry_key}"
}

# What the API task does on AWS: send events, read and write online features, read the Feast registry.
data "aws_iam_policy_document" "task" {
  statement {
    sid       = "Events"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.events.arn}/events/*"]
  }
  statement {
    sid       = "OnlineFeatures"
    actions   = ["dynamodb:BatchGetItem", "dynamodb:GetItem", "dynamodb:BatchWriteItem", "dynamodb:PutItem", "dynamodb:DescribeTable"]
    resources = [aws_dynamodb_table.visitor_activity.arn]
  }
  statement {
    sid       = "FeastRegistry"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.events.arn}/${local.feast_registry_key}"]
  }
  statement {
    sid       = "FeastRegistryBucket" # Feast's S3 registry calls HeadBucket first
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.events.arn]
  }
}

resource "aws_iam_role_policy" "task" {
  name   = "online-loop"
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task.json
}
