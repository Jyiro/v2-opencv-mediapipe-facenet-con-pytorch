#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "=== Instalador LIS-Vision (Linux Mint / Ubuntu - Modo EdgeFace ONNX sin PyTorch) ==="

echo "[1/5] Instalando paquetes del sistema (apt)..."
sudo apt-get update
PKG_FREENECT="libfreenect0.5"
if apt-cache show libfreenect0.5t64 >/dev/null 2>&1; then
  PKG_FREENECT="libfreenect0.5t64"
fi
sudo apt-get install -y \
  python3 python3-venv python3-pip \
  git libgl1 libglib2.0-0 libusb-1.0-0 \
  "$PKG_FREENECT" freenect

echo "[2/5] Configurando permisos USB/Serie (Arduino y Kinect)..."
sudo usermod -aG dialout,plugdev "$USER" || true

echo "[3/5] Creando entorno virtual liviano en .venv-lis..."
if [ ! -d ".venv-lis" ]; then
  python3 -m venv .venv-lis
fi
.venv-lis/bin/python -m pip install --upgrade pip
.venv-lis/bin/pip install -r requirements-onnx.txt

echo "[4/5] Verificando modelo EdgeFace-S ONNX..."
MODELO_ONNX="modelos_onnx/edgeface_s_gamma_05.onnx"
if [ ! -f "$MODELO_ONNX" ]; then
  echo "ERROR: No se encontró $MODELO_ONNX en el repositorio."
  exit 1
fi

echo "[5/5] Generando lanzador iniciar_mint.sh..."
cat > iniciar_mint.sh <<'EOF'
#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
git pull --ff-only || true
exec "$DIR/.venv-lis/bin/python" "$DIR/iniciar_demo.py" --sin-ventana --host 0.0.0.0 "$@"
EOF
chmod +x iniciar_mint.sh

echo "Listo. Cerrá y volvé a abrir sesión para aplicar grupos dialout/plugdev."
echo "Para iniciar ejecutá: ./iniciar_mint.sh (ya arranca headless y con --host 0.0.0.0)"

