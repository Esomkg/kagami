# M8 LLM layer: the API calls Amazon Nova Micro through the EU cross-region inference profile, which may route a
# request to any EU region, so the foundation-model ARN is allowed in every region. Nothing else in Bedrock.
locals {
  llm_model_id = "eu.amazon.nova-micro-v1:0"
}

data "aws_iam_policy_document" "task_llm" {
  statement {
    sid     = "NovaMicroInvoke"
    actions = ["bedrock:InvokeModel"]
    resources = [
      "arn:aws:bedrock:${var.aws_region}:${data.aws_caller_identity.current.account_id}:inference-profile/${local.llm_model_id}",
      "arn:aws:bedrock:*::foundation-model/amazon.nova-micro-v1:0",
    ]
  }
}

resource "aws_iam_role_policy" "task_llm" {
  name   = "llm"
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task_llm.json
}
