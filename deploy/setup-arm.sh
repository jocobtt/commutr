#!/bin/bash
# Quick setup script for Raspberry Pi / Jetson Nano deployment
#
# Usage:
#   chmod +x deploy/setup-arm.sh
#   ./deploy/setup-arm.sh

set -e

echo "==================================="
echo "Commutr ARM Deployment Setup"
echo "==================================="
echo ""

# Check if running on ARM
ARCH=$(uname -m)
if [[ ! "$ARCH" =~ ^(aarch64|armv7l|armv8)$ ]]; then
    echo "Warning: This script is designed for ARM devices (Raspberry Pi, Jetson Nano)"
    echo "Detected architecture: $ARCH"
    read -p "Continue anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Docker not found. Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
    echo ""
    echo "Docker installed. Please log out and back in for group changes to take effect."
    echo "Then run this script again."
    exit 0
fi

# Check if user is in docker group
if ! groups | grep -q docker; then
    echo "Adding user to docker group..."
    sudo usermod -aG docker $USER
    echo "Please log out and back in for group changes to take effect."
    exit 0
fi

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo ""
    echo "==================================="
    echo "IMPORTANT: Edit .env file with your API keys"
    echo "==================================="
    echo "Required variables:"
    echo "  - WMATA_API_KEY"
    echo "  - TWILIO_ACCOUNT_SID"
    echo "  - TWILIO_AUTH_TOKEN"
    echo "  - TWILIO_PHONE_NUMBER"
    echo "  - RECIPIENT_PHONE_NUMBER"
    echo "  - MAPS_API_KEY"
    echo ""
    read -p "Press Enter to edit .env file now..."
    ${EDITOR:-nano} .env
fi

# Create data directory
echo "Creating data directory..."
mkdir -p data logs

# Check available memory
TOTAL_MEM=$(free -m | awk '/^Mem:/{print $2}')
echo ""
echo "Detected RAM: ${TOTAL_MEM}MB"

if [ $TOTAL_MEM -lt 3500 ]; then
    echo "Warning: Less than 4GB RAM detected."
    echo "Consider reducing memory limits in docker-compose.arm.yml"
    echo ""
fi

# Check if swap is enabled
SWAP=$(free -m | awk '/^Swap:/{print $2}')
if [ $SWAP -eq 0 ]; then
    echo "No swap space detected."
    read -p "Would you like to create a 2GB swap file? (recommended for <4GB RAM) (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Creating 2GB swap file..."
        sudo fallocate -l 2G /swapfile
        sudo chmod 600 /swapfile
        sudo mkswap /swapfile
        sudo swapon /swapfile
        echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
        echo "Swap enabled successfully."
    fi
fi

# Build and start services
echo ""
echo "Building Docker images..."
docker-compose -f docker-compose.arm.yml build

echo ""
echo "Starting services..."
docker-compose -f docker-compose.arm.yml up -d

# Wait for service to be ready
echo ""
echo "Waiting for service to be ready..."
sleep 10

# Check health
echo "Checking service health..."
if curl -f -s http://localhost:8000/health > /dev/null; then
    echo "✓ Service is healthy!"
else
    echo "✗ Service health check failed. Checking logs..."
    docker-compose -f docker-compose.arm.yml logs --tail=50
    exit 1
fi

# Display status
echo ""
echo "==================================="
echo "Deployment Status"
echo "==================================="
docker-compose -f docker-compose.arm.yml ps

echo ""
echo "==================================="
echo "Setup Complete!"
echo "==================================="
echo ""
echo "Service is running at: http://localhost:8000"
echo ""
echo "Useful commands:"
echo "  View logs:    docker-compose -f docker-compose.arm.yml logs -f"
echo "  Stop:         docker-compose -f docker-compose.arm.yml down"
echo "  Restart:      docker-compose -f docker-compose.arm.yml restart"
echo "  Status:       docker-compose -f docker-compose.arm.yml ps"
echo ""
echo "Next steps:"
echo "  1. Set up auto-start: sudo cp deploy/systemd/commutr.service /etc/systemd/system/"
echo "  2. Expose webhooks: Install Tailscale Funnel or ngrok (see docs/DEPLOYMENT.md)"
echo "  3. Configure Twilio webhook URLs"
echo "  4. Test arrival confirmation flow"
echo ""
echo "For detailed instructions, see: docs/DEPLOYMENT.md"
echo ""
