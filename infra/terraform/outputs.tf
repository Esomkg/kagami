output "site_url" {
  description = "Frontend (and, with alb_enabled, the API on the same origin)"
  value       = "https://${aws_cloudfront_distribution.web.domain_name}"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "dvc_remote" {
  description = "Set as the DVC_REMOTE repository variable in GitHub; locally: dvc remote add -d s3 <this>"
  value       = "s3://${aws_s3_bucket.dvc.id}"
}

output "web_bucket" {
  description = "Set as the WEB_BUCKET repository variable in GitHub"
  value       = aws_s3_bucket.web.id
}

output "cloudfront_distribution_id" {
  description = "Set as the CLOUDFRONT_DISTRIBUTION_ID repository variable in GitHub"
  value       = aws_cloudfront_distribution.web.id
}

output "github_deploy_role_arn" {
  description = "Set as the AWS_DEPLOY_ROLE_ARN repository variable in GitHub (main branch only)"
  value       = aws_iam_role.github_deploy.arn
}

output "ecs_cluster" {
  value = aws_ecs_cluster.main.name
}

output "ecs_service" {
  value = aws_ecs_service.api.name
}

output "events_s3_uri" {
  description = "Where Firehose writes visitor events; KAGAMI_EVENTS_S3_URI for `python -m kagami.events export`"
  value       = "s3://${aws_s3_bucket.events.id}/events/"
}

output "feast_registry" {
  description = "KAGAMI_FEAST_REGISTRY for `KAGAMI_FEAST_YAML=feature_store.aws.yaml python -m kagami.online apply`"
  value       = local.feast_registry_uri
}
