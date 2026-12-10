data "aws_caller_identity" "current" {}

# Default VPC + public subnets: no NAT gateway charges.
data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_ecr_repository" "api" {
  name                 = var.project
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 5 most recent images (each is ~2 GB with SigLIP baked in)"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${var.project}"
  retention_in_days = 14
}

resource "aws_ecs_cluster" "main" {
  name = var.project
}

resource "aws_security_group" "api" {
  name        = "${var.project}-api"
  description = "Kagami API tasks"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# Tasks only accept traffic from the ALB; with alb_enabled = false nothing can reach them.
resource "aws_vpc_security_group_ingress_rule" "api_alb" {
  count                        = local.alb_count
  security_group_id            = aws_security_group.api.id
  description                  = "API via ALB"
  ip_protocol                  = "tcp"
  from_port                    = 8000
  to_port                      = 8000
  referenced_security_group_id = aws_security_group.alb[0].id
}

resource "aws_ecs_task_definition" "api" {
  family                   = var.project
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn
  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name         = "api"
    image        = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
    essential    = true
    portMappings = [{ containerPort = 8000, protocol = "tcp" }]
    environment = [
      # Same origin as the frontend through CloudFront; listed for direct calls to the ALB.
      { name = "KAGAMI_CORS_ORIGINS", value = jsonencode(["https://${aws_cloudfront_distribution.web.domain_name}"]) },
      { name = "KAGAMI_AWS_REGION", value = var.aws_region },
      { name = "KAGAMI_EVENTS_SINK", value = "s3" },
      { name = "KAGAMI_EVENTS_S3_URI", value = "s3://${aws_s3_bucket.events.id}/events/" },
      { name = "KAGAMI_TRUSTED_PROXIES", value = "2" }, # CloudFront + ALB
      { name = "KAGAMI_FEAST_YAML", value = "feature_store.aws.yaml" },
      { name = "KAGAMI_FEAST_REGISTRY", value = local.feast_registry_uri },
      { name = "KAGAMI_FEAST_TABLE_PREFIX", value = var.project },
      { name = "KAGAMI_LLM_PROVIDER", value = "bedrock" },
      { name = "KAGAMI_LLM_MODEL_ID", value = local.llm_model_id },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.api.name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

resource "aws_ecs_service" "api" {
  name            = "${var.project}-api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true # pulls from ECR without a NAT gateway
  }

  # The first /health loads SigLIP.
  health_check_grace_period_seconds = var.alb_enabled ? 120 : null

  dynamic "load_balancer" {
    for_each = var.alb_enabled ? [1] : []
    content {
      target_group_arn = aws_lb_target_group.api["blue"].arn
      container_name   = "api"
      container_port   = 8000
      advanced_configuration {
        alternate_target_group_arn = aws_lb_target_group.api["green"].arn
        production_listener_rule   = aws_lb_listener_rule.production[0].arn
        role_arn                   = aws_iam_role.ecs_infra.arn
      }
    }
  }

  deployment_configuration {
    strategy             = var.alb_enabled ? "CANARY" : "ROLLING"
    bake_time_in_minutes = var.alb_enabled ? var.canary_bake_minutes : null
    dynamic "canary_configuration" {
      for_each = var.alb_enabled ? [1] : []
      content {
        canary_percent              = var.canary_percent
        canary_bake_time_in_minutes = var.canary_bake_minutes
      }
    }
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  # Roll back automatically if an alarm fires while a deployment is shifting traffic or baking. The block stays
  # (disabled) without the ALB: removing it makes the provider send an UpdateService that ECS rejects.
  alarms {
    alarm_names = var.alb_enabled ? concat(aws_cloudwatch_metric_alarm.api_5xx[*].alarm_name, aws_cloudwatch_metric_alarm.latency_p95[*].alarm_name) : local.rollback_alarm_names
    enable      = var.alb_enabled
    rollback    = var.alb_enabled
  }

  # CI deploys new task definition revisions; don't fight it on the next apply.
  lifecycle {
    ignore_changes = [task_definition]
  }
}
