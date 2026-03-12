
#!/bin/bash
# Automated setup script for College Knowledge Assistant
# This script handles the complete installation process

set -e  # Exit on error

echo "=========================================="
echo "College Knowledge Assistant Setup"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Check Python version
echo "Checking Python version..."
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
if (( $(echo "$PYTHON_VERSION < 3.10" | bc -l) )); then
    print_error "Python 3.10 or higher required. Found: $PYTHON_VERSION"
    exit 1
fi

print_success "Python $PYTHON_VERSION found"

# Check if Ollama is installed
echo ""
echo "Checking for Ollama..."
if ! command -v ollama &> /dev/null; then
    print_info "Ollama not found. Installing..."
    
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        print_info "Detected macOS. Installing via curl..."
        curl -fsSL https://ollama.com/install.sh | sh
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        print_info "Detected Linux. Installing via curl..."
        curl -fsSL https://ollama.com/install.sh | sh
    else
        print_error "Unsupported OS. Please install Ollama manually from https://ollama.com"
        exit 1
    fi
else
    print_success "Ollama already installed"
fi

# Pull LLM model
echo ""
echo "Checking for LLM models..."
if ollama list | grep -q "llama3"; then
    print_success "Llama3 model already downloaded"
else
    print_info "Downloading Llama3 model (this may take a few minutes)..."
    ollama pull llama3
    print_success "Llama3 model downloaded"
fi

# Create virtual environment
echo ""
echo "Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
print_info "Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
echo ""
echo "Installing Python dependencies..."
print_info "This may take several minutes..."

# Install PyTorch first (better error handling)
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS
    pip install torch torchvision torchaudio --quiet
else
    # Linux (CPU version)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
fi

# Install other requirements
pip install -r requirements.txt --quiet

print_success "All dependencies installed"

# Download NLTK data
echo ""
print_info "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)"
print_success "NLTK data downloaded"

# Create necessary directories
echo ""
echo "Creating data directories..."
mkdir -p data/uploads
mkdir -p data/vectordb
mkdir -p data/chat_history
print_success "Directories created"

# Test imports
echo ""
echo "Testing installation..."
python3 -c "
import fastapi
import chromadb
import sentence_transformers
from transformers import AutoTokenizer
print('All critical imports successful!')
" 2>&1

if [ $? -eq 0 ]; then
    print_success "Installation test passed"
else
    print_error "Installation test failed"
    exit 1
fi

# Create run script
echo ""
echo "Creating run script..."
cat > run.sh << 'EOF'
#!/bin/bash
# Run script for College Knowledge Assistant

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Activate virtual environment
source venv/bin/activate

# Start Ollama in background if not running
if ! pgrep -x "ollama" > /dev/null; then
    print_info "Starting Ollama server..."
    ollama serve &
    sleep 3
    print_success "Ollama started"
else
    print_info "Ollama already running"
fi

# Start backend
print_info "Starting backend server..."
cd backend
uvicorn main:app --reload --port 8000 &
BACKEND_PID=$!
cd ..
sleep 3

# Start frontend (Next.js)
print_info "Starting frontend..."
cd frontend-next
npm run dev &
FRONTEND_PID=$!
cd ..

print_success "System is running!"
echo ""
echo "Backend API: http://localhost:8000"
echo "Frontend UI: http://localhost:3000"
echo ""
echo "Press Ctrl+C to stop all services"

# Wait for user interrupt
trap 'kill $BACKEND_PID $FRONTEND_PID; exit' INT
wait
EOF

chmod +x run.sh
print_success "Run script created"

# Summary
echo ""
echo "=========================================="
echo "Setup Complete! 🎉"
echo "=========================================="
echo ""
echo "To start the system:"
echo "  ./run.sh"
echo ""
echo "Or start services manually:"
echo "  Terminal 1: ollama serve"
echo "  Terminal 2: cd backend && uvicorn main:app --reload --port 8000"
echo "  Terminal 3: cd frontend-next && npm install && npm run dev"
echo ""
echo "Access the app at: http://localhost:3000"
echo "=========================================="
