document.addEventListener("DOMContentLoaded", () => {
  const canvases = [0, 1, 2, 3].map((i) => document.getElementById(`canvas${i}`));
  const contexts = canvases.map((c) => c.getContext("2d"));

  canvases.forEach((canvas, idx) => {
    const ctx = contexts[idx];
    let drawing = false;
    let lastX = 0;
    let lastY = 0;

    const getPos = (e) => {
      const rect = canvas.getBoundingClientRect();
      return [e.clientX - rect.left, e.clientY - rect.top];
    };

    canvas.addEventListener("mousedown", (e) => {
      drawing = true;
      [lastX, lastY] = getPos(e);
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!drawing) return;
      const [x, y] = getPos(e);
      ctx.beginPath();
      ctx.strokeStyle = document.getElementById("selColor").value;
      ctx.lineWidth = Number(document.getElementById("selWidth").value);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.moveTo(lastX, lastY);
      ctx.lineTo(x, y);
      ctx.stroke();
      [lastX, lastY] = [x, y];
    });

    ["mouseup", "mouseleave"].forEach((evt) =>
      canvas.addEventListener(evt, () => {
        drawing = false;
      })
    );
  });

  document.getElementById("clearBtn").addEventListener("click", () => {
    contexts.forEach((ctx) => ctx.clearRect(0, 0, 80, 80));
    document.getElementById("outputArray").textContent = 'Click "Get NumPy Array" after drawing...';
  });

  document.getElementById("exportBtn").addEventListener("click", () => {
    const rows = contexts.map((ctx) => {
      const { data } = ctx.getImageData(0, 0, 80, 80);
      // Ink coverage comes from the alpha channel (0 = empty, 255 = full ink), so
      // every pen colour gives the same values. Averaging RGB made blue ink top out
      // near 7.6 instead of 16, the scale of scikit-learn's digits data.
      const ink = new Float32Array(6400);
      for (let i = 0; i < data.length; i += 4) {
        ink[i / 4] = data[i + 3];
      }

      // Downsample 80x80 into 8x8 blocks (10x10 pixels per block) scaled to [0, 16]
      const grid = [];
      for (let by = 0; by < 8; by++) {
        for (let bx = 0; bx < 8; bx++) {
          let blockSum = 0;
          for (let py = 0; py < 10; py++) {
            for (let px = 0; px < 10; px++) {
              blockSum += ink[(by * 10 + py) * 80 + (bx * 10 + px)];
            }
          }
          grid.push(((blockSum / 100 / 255) * 16).toFixed(2));
        }
      }
      return `    [${grid.join(", ")}]`;
    });

    document.getElementById("outputArray").textContent = `HAND_DRAWN = np.array([\n${rows.join(",\n")}\n])`;
  });
});
