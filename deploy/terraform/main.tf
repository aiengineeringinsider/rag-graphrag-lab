# Managed Postgres, Redis and secrets on AWS (Chapter 20).

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
  backend "s3" {
    bucket       = "acme-terraform-state"
    key          = "rag/prod/terraform.tfstate"
    region       = "us-east-1"
    use_lockfile = true
  }
}

variable "env"        { type = string }
variable "subnet_ids" { type = list(string) }
variable "db_sg_id"   { type = string }

provider "aws" { region = "us-east-1" }

resource "aws_s3_bucket" "documents" {
  bucket = "acme-rag-documents-${var.env}"
}

resource "aws_s3_bucket_versioning" "documents" {
  bucket = aws_s3_bucket.documents.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_db_subnet_group" "rag" {
  name       = "rag-${var.env}"
  subnet_ids = var.subnet_ids
}

resource "aws_db_instance" "rag" {
  identifier                  = "rag-${var.env}"
  engine                      = "postgres"
  engine_version              = "17"
  instance_class              = "db.r7g.xlarge"
  allocated_storage           = 200
  storage_encrypted           = true
  multi_az                    = true
  db_name                     = "rag"
  username                    = "rag_admin"
  manage_master_user_password = true
  db_subnet_group_name        = aws_db_subnet_group.rag.name
  vpc_security_group_ids      = [var.db_sg_id]
  backup_retention_period     = 14
  deletion_protection         = true
  lifecycle { prevent_destroy = true }
}

resource "aws_elasticache_subnet_group" "rag" {
  name       = "rag-${var.env}"
  subnet_ids = var.subnet_ids
}

resource "aws_elasticache_replication_group" "rag" {
  replication_group_id       = "rag-${var.env}"
  description                = "RAG query and session cache"
  engine                     = "valkey"
  node_type                  = "cache.r7g.large"
  num_cache_clusters         = 2
  automatic_failover_enabled = true
  multi_az_enabled           = true
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
  subnet_group_name          = aws_elasticache_subnet_group.rag.name
}

output "db_endpoint"    { value = aws_db_instance.rag.endpoint }
output "redis_endpoint" { value = aws_elasticache_replication_group.rag.primary_endpoint_address }
