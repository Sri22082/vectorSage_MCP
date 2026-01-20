#!/bin/bash

# VectorSage AWS Deployment Script
# This script builds and deploys VectorSage to AWS ECS

set -e

# Configuration
PROJECT_NAME="vectorsage"
ENVIRONMENT="${ENVIRONMENT:-dev}"
AWS_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."

    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI is not installed. Please install it first."
        exit 1
    fi

    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi

    if [ ! -f ".env" ]; then
        log_error ".env file not found. Please create it from .env.example"
        exit 1
    fi

    log_success "Prerequisites check passed"
}

# Create ECR repository
create_ecr_repository() {
    log_info "Creating ECR repository..."

    if ! aws ecr describe-repositories --repository-names ${PROJECT_NAME} --region ${AWS_REGION} &> /dev/null; then
        aws ecr create-repository \
            --repository-name ${PROJECT_NAME} \
            --region ${AWS_REGION} \
            --image-scanning-configuration scanOnPush=true \
            --image-tag-mutability MUTABLE

        log_success "ECR repository created"
    else
        log_info "ECR repository already exists"
    fi
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building Docker image..."

    # Get ECR login token
    aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

    # Build image
    docker build -t ${PROJECT_NAME}:${ENVIRONMENT} .

    # Tag image
    docker tag ${PROJECT_NAME}:${ENVIRONMENT} ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${PROJECT_NAME}:${ENVIRONMENT}

    # Push image
    log_info "Pushing image to ECR..."
    docker push ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${PROJECT_NAME}:${ENVIRONMENT}

    log_success "Image pushed to ECR"
}

# Deploy CloudFormation stack
deploy_cloudformation() {
    log_info "Deploying CloudFormation stack..."

    STACK_NAME="${PROJECT_NAME}-${ENVIRONMENT}"

    # Check if stack exists
    if aws cloudformation describe-stacks --stack-name ${STACK_NAME} --region ${AWS_REGION} &> /dev/null; then
        OPERATION="update-stack"
        log_info "Updating existing CloudFormation stack"
    else
        OPERATION="create-stack"
        log_info "Creating new CloudFormation stack"
    fi

    # Deploy stack
    aws cloudformation ${OPERATION} \
        --stack-name ${STACK_NAME} \
        --template-body file://aws/cloudformation.yml \
        --parameters \
            ParameterKey=ProjectName,ParameterValue=${PROJECT_NAME} \
            ParameterKey=Environment,ParameterValue=${ENVIRONMENT} \
            ParameterKey=VpcId,ParameterValue=${VPC_ID} \
            ParameterKey=SubnetIds,ParameterValue=\"${SUBNET_IDS}\" \
        --capabilities CAPABILITY_IAM \
        --region ${AWS_REGION} \
        --tags \
            Key=Project,Value=${PROJECT_NAME} \
            Key=Environment,Value=${ENVIRONMENT}

    # Wait for stack creation/update to complete
    log_info "Waiting for CloudFormation stack deployment..."
    aws cloudformation wait stack-${OPERATION//-stack/}-complete --stack-name ${STACK_NAME} --region ${AWS_REGION}

    log_success "CloudFormation stack deployed successfully"
}

# Get stack outputs
get_stack_outputs() {
    log_info "Getting stack outputs..."

    STACK_NAME="${PROJECT_NAME}-${ENVIRONMENT}"

    # Get outputs
    aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${AWS_REGION} \
        --query 'Stacks[0].Outputs' \
        --output table
}

# Update ECS service
update_ecs_service() {
    log_info "Updating ECS service..."

    STACK_NAME="${PROJECT_NAME}-${ENVIRONMENT}"

    # Get cluster and service names from stack outputs
    CLUSTER_NAME=$(aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${AWS_REGION} \
        --query 'Stacks[0].Outputs[?OutputKey==`ECSClusterName`].OutputValue' \
        --output text)

    SERVICE_NAME=$(aws cloudformation describe-stacks \
        --stack-name ${STACK_NAME} \
        --region ${AWS_REGION} \
        --query 'Stacks[0].Outputs[?OutputKey==`ECSServiceName`].OutputValue' \
        --output text)

    # Force new deployment
    aws ecs update-service \
        --cluster ${CLUSTER_NAME} \
        --service ${SERVICE_NAME} \
        --force-new-deployment \
        --region ${AWS_REGION}

    log_success "ECS service updated"
}

# Main deployment function
deploy() {
    log_info "Starting VectorSage deployment to AWS..."

    check_prerequisites
    create_ecr_repository
    build_and_push_image
    deploy_cloudformation
    update_ecs_service
    get_stack_outputs

    log_success "VectorSage deployed successfully to AWS!"
    log_info "You can now access your VectorSage MCP server through the ECS service"
}

# Help function
show_help() {
    cat << EOF
VectorSage AWS Deployment Script

Usage: $0 [OPTIONS]

Options:
    -e, --environment ENV    Set environment (dev, staging, prod) [default: dev]
    -r, --region REGION      Set AWS region [default: us-east-1]
    --vpc-id VPC_ID          VPC ID for ECS tasks
    --subnet-ids IDS         Comma-separated list of subnet IDs
    -h, --help              Show this help message

Environment Variables:
    ENVIRONMENT             Environment name (dev, staging, prod)
    AWS_DEFAULT_REGION      AWS region
    VPC_ID                  VPC ID for ECS tasks
    SUBNET_IDS              Comma-separated subnet IDs

Examples:
    # Deploy to dev environment
    $0

    # Deploy to production
    ENVIRONMENT=prod $0

    # Deploy with specific VPC and subnets
    $0 --vpc-id vpc-12345 --subnet-ids subnet-123,subnet-456

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -e|--environment)
            ENVIRONMENT="$2"
            shift 2
            ;;
        -r|--region)
            AWS_REGION="$2"
            shift 2
            ;;
        --vpc-id)
            VPC_ID="$2"
            shift 2
            ;;
        --subnet-ids)
            SUBNET_IDS="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Set default values
ENVIRONMENT="${ENVIRONMENT:-dev}"
AWS_REGION="${AWS_DEFAULT_REGION:-us-east-1}"

# Run deployment
deploy