function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(242, 239, 233);
  brush.load();
  brush.seed(11);

  // ---------- helpers ----------
  const cw = (pts) => {
    // ensure clockwise (screen coords, y down) so the bleed sits outside
    let s = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      s += (b[0] - a[0]) * (b[1] + a[1]);
    }
    return s < 0 ? pts.slice().reverse() : pts;
  };

  const ring = (cx, cy, r, n, squash) => {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const a = (360 / n) * i;
      pts.push([cx + cos(a) * r, cy + sin(a) * r * (squash || 1)]);
    }
    return cw(pts);
  };

  const wash = (pts, col, op, bl, tex, bord, curv, doHatch, hSp, hAng, hCol) => {
    if (doHatch) {
      brush.pick("charcoal");
      brush.stroke(hCol);
      brush.strokeWeight(0.9);
      brush.hatch(hSp, hAng);
    } else {
      brush.noStroke();
    }
    brush.fill(col, op);
    brush.bleed(bl, "out");
    brush.fillTexture(tex, bord);
    brush.beginShape(curv);
    for (const p of pts) brush.vertex(p[0], p[1]);
    brush.endShape(CLOSE);
    if (doHatch) brush.noHatch();
    brush.noStroke();
  };

  const petalPts = (cx, cy, a, r0, r1, w0, w1) => {
    const dx = cos(a), dy = sin(a);
    const px = -sin(a), py = cos(a);
    const side = (sgn) => {
      const out = [];
      const ts = [0, 0.28, 0.58, 0.85, 1];
      for (const t of ts) {
        const r = lerp(r0, r1, pow(t, 0.9));
        const w = lerp(w0, w1, pow(t, 0.75)) * sgn;
        out.push([cx + dx * r + px * w, cy + dy * r + py * w]);
      }
      return out;
    };
    return cw(side(1).concat(side(-1).reverse()));
  };

  // ---------- soft halo wash behind the head ----------
  wash(
    ring(0, -34, 128, 16, 0.94),
    "#d9d5cd", 62, 0.4, 0.85, 0.35, 0.85, false
  );

  // ---------- back layer of petals (lighter gray wash) ----------
  for (let i = 0; i < 12; i++) {
    const a = i * 30 - 8 + random(-2, 2);
    wash(
      petalPts(0, -34, a, 34, 98 + random(-5, 5), 21, 3),
      "#4a4a4a", 84, 0.32, 0.7 + random(-0.08, 0.08), 0.45, 0.55, false
    );
  }

  // ---------- front layer of petals (deeper charcoal) ----------
  for (let i = 0; i < 12; i++) {
    const a = i * 30 + 7 + random(-2, 2);
    wash(
      petalPts(0, -34, a, 32, 90 + random(-5, 5), 18, 2.5),
      "#383838", 118, 0.27, 0.72 + random(-0.08, 0.08), 0.5, 0.5, false
    );
  }

  // ---------- a few pooled darker petals for depth ----------
  wash(petalPts(0, -34, -52, 32, 84, 15, 2.5), "#2c2c2c", 118, 0.26, 0.78, 0.5, 0.5, false);
  wash(petalPts(0, -34, 122, 32, 86, 15, 2.5), "#2c2c2c", 116, 0.26, 0.78, 0.5, 0.5, false);
  wash(petalPts(0, -34, 32, 32, 88, 15, 2.5), "#303030", 112, 0.27, 0.76, 0.5, 0.5, false);

  // ---------- sunflower centre: outer disc ----------
  wash(
    ring(0, -34, 36, 14, 1),
    "#262626", 158, 0.22, 0.7, 0.55, 0.45,
    true, 6, 35, "#1c1c1c"
  );

  // ---------- centre: darker pooled core ----------
  wash(
    ring(0, -33, 17, 12, 1),
    "#141414", 172, 0.2, 0.8, 0.6, 0.4,
    true, 5, -25, "#101010"
  );

  // ---------- stem ----------
  wash(
    cw([
      [-4, 38], [-7, 86], [-6, 132], [-2, 168], [3, 170], [8, 130], [8, 84], [5, 40]
    ]),
    "#454545", 116, 0.28, 0.68, 0.5, 0.45, false
  );

  // ---------- left leaf ----------
  wash(
    cw([
      [-6, 92], [-30, 84], [-56, 74], [-72, 60], [-62, 52], [-36, 56], [-14, 68], [-4, 80]
    ]),
    "#525252", 96, 0.3, 0.72, 0.5, 0.5,
    true, 8, -32, "#3e3e3e"
  );

  // ---------- right leaf ----------
  wash(
    cw([
      [7, 118], [30, 112], [55, 102], [70, 88], [60, 80], [35, 84], [14, 96], [5, 106]
    ]),
    "#4c4c4c", 98, 0.3, 0.72, 0.5, 0.5,
    true, 8, 30, "#3a3a3a"
  );

  // ---------- sparse broken ink outlines ----------
  brush.pick("marker2");
  brush.stroke("#242424");
  brush.strokeWeight(0.9);
  // petal edge accents (broken, not continuous)
  brush.line(-58, -78, -44, -66);
  brush.line(44, -70, 58, -82);
  brush.line(-16, -108, -6, -112);
  brush.line(14, -106, 24, -100);
  brush.line(66, -20, 72, -6);
  brush.line(-70, -14, -64, 0);
  // centre rim hints
  brush.line(-24, -50, -12, -58);
  brush.line(12, -56, 24, -48);
  // stem edge, broken
  brush.line(-6, 58, -7, 84);
  brush.line(-6, 118, -3, 148);
  // leaf veins
  brush.line(-10, 78, -52, 64);
  brush.line(12, 102, 50, 90);

  brush.noStroke();
}