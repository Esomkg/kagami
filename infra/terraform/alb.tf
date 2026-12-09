# Optional ALB (alb_enabled = true) with ECS-native canary deployments. CloudFront is its only client: the
# security group admits CloudFront's origin-facing ranges and the listener requires a secret header.
# On each deploy ECS starts the new revision in the idle target group, shifts canary_percent of traffic to it,
# bakes, then shifts the rest; if a deployment alarm fires (5xx, p95 latency) it shifts traffic back and
# rolls the service back to the previous revision.

locals {
  alb_count = var.alb_enabled ? 1 : 0
}

data "aws_ec2_managed_prefix_list" "cloudfront" {
  name = "com.amazonaws.global.cloudfront.origin-facing"
}

resource "random_password" "origin_secret" {
  length  = 32
  special = false
}

resource "aws_security_group" "alb" {
  count       = local.alb_count
  name        = "${var.project}-alb"
  description = "Kagami ALB, reachable from CloudFront only"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description     = "HTTP from CloudFront"
    from_port       = 80
    to_port         = 80
    protocol        = "tcp"
    prefix_list_ids = [data.aws_ec2_managed_prefix_list.cloudfront.id]
  }

  egress {
    description = "To API tasks"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [data.aws_vpc.default.cidr_block]
  }
}

resource "aws_lb" "api" {
  count              = local.alb_count
  name               = "${var.project}-api"
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb[0].id]
  subnets            = data.aws_subnets.default.ids
  idle_timeout       = 60
}

# Two target groups: ECS alternates which one is production on every deployment.
resource "aws_lb_target_group" "api" {
  for_each             = var.alb_enabled ? toset(["blue", "green"]) : toset([])
  name                 = "${var.project}-${each.key}"
  port                 = 8000
  protocol             = "HTTP"
  target_type          = "ip"
  vpc_id               = data.aws_vpc.default.id
  deregistration_delay = 30

  health_check {
    path                = "/health"
    matcher             = "200"
    interval            = 15
    timeout             = 10
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  count             = local.alb_count
  load_balancer_arn = aws_lb.api[0].arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "fixed-response"
    fixed_response {
      content_type = "text/plain"
      message_body = "forbidden"
      status_code  = "403"
    }
  }
}

resource "aws_lb_listener_rule" "production" {
  count        = local.alb_count
  listener_arn = aws_lb_listener.http[0].arn
  priority     = 10

  action {
    type = "forward"
    forward {
      target_group {
        arn    = aws_lb_target_group.api["blue"].arn
        weight = 100
      }
      target_group {
        arn    = aws_lb_target_group.api["green"].arn
        weight = 0
      }
    }
  }

  condition {
    http_header {
      http_header_name = "X-Kagami-Origin"
      values           = [random_password.origin_secret.result]
    }
  }

  # ECS shifts the weights during deployments.
  lifecycle {
    ignore_changes = [action]
  }
}

# Role ECS assumes to modify the listener rule during canary traffic shifts. Kept when alb_enabled = false:
# a deployment started under the canary strategy still needs it to finish, and IAM roles are free.
data "aws_iam_policy_document" "ecs_infra_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ecs_infra" {
  name               = "${var.project}-ecs-infra"
  assume_role_policy = data.aws_iam_policy_document.ecs_infra_assume.json
}

resource "aws_iam_role_policy_attachment" "ecs_infra" {
  role       = aws_iam_role.ecs_infra.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonECSInfrastructureRolePolicyForLoadBalancers"
}
