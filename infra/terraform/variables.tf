variable "project" {
  type    = string
  default = "kagami"
}

variable "aws_region" {
  type    = string
  default = "eu-north-1"
}

variable "github_repo" {
  description = "GitHub repo allowed to assume the deploy role, e.g. Esomkg/kagami"
  type        = string
}

variable "github_repo_with_ids" {
  description = "Repo path with immutable IDs as it appears in the OIDC sub claim, e.g. Esomkg@1/kagami@2. Empty if tokens use plain owner/repo."
  type        = string
  default     = ""
}

variable "create_github_oidc_provider" {
  description = "Create the token.actions.githubusercontent.com OIDC provider (false when the account already has one)"
  type        = bool
  default     = false
}

variable "image_tag" {
  type    = string
  default = "latest"
}

variable "task_cpu" {
  type    = number
  default = 1024
}

variable "task_memory" {
  description = "MiB; a task serving SigLIP, the scene index and the hybrid recommender uses about 0.5 GB"
  type        = number
  default     = 2048
}

variable "events_retention_days" {
  description = "Days visitor events are kept in S3"
  type        = number
  default     = 400
}

variable "desired_count" {
  description = "Number of API tasks. 0 stops compute charges while keeping the infrastructure."
  type        = number
  default     = 0
}

variable "alb_enabled" {
  description = "Serve the API through an ALB behind CloudFront, with canary deployments (~$0.02/hour while it exists)"
  type        = bool
  default     = false
}

variable "canary_percent" {
  description = "Share of traffic sent to a new revision before the rest is shifted"
  type        = number
  default     = 10
}

variable "canary_bake_minutes" {
  description = "Minutes to watch the deployment alarms after the canary shift and again after the full shift"
  type        = number
  default     = 5
}

variable "alb_5xx_alarm_count" {
  description = "5xx responses per minute from the API that trigger the alarm (and a deployment rollback)"
  type        = number
  default     = 3
}

variable "latency_p95_alarm_s" {
  description = "API p95 response time (seconds, per minute) that triggers the alarm (and a deployment rollback)"
  type        = number
  default     = 2
}

variable "alarm_email" {
  description = "Email subscribed to the alarm SNS topic (confirm the AWS email once); empty = no subscription"
  type        = string
  default     = ""
}
