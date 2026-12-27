function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(250, 246, 236);
  brush.load();
  brush.seed(7);

  const cx = 0, cy = -20;

  // ---- stem ----
  brush.pick("marker2");
  brush.strokeWeight(0.6);
  brush.noStroke();
  brush.fill("seagreen", 90);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.5, 0.3);
  brush.beginShape(0.4);
  brush.vertex(cx - 9, cy + 40);
  brush.vertex(cx - 4, cy + 110);
  brush.vertex(cx + 2, cy + 170);
  brush.vertex(cx + 10, cy + 175);
  brush.vertex(cx + 6, cy + 110);
  brush.vertex(cx + 5, cy + 42);
  brush.endShape(CLOSE);

  // ---- leaves ----
  brush.pick("marker2");
  brush.noStroke();
  brush.fill("seagreen", 100);
  brush.bleed(0.35, "out");
  brush.fillTexture(0.6, 0.4);
  brush.beginShape(0.5);
  brush.vertex(cx - 4, cy + 95);
  brush.vertex(cx - 60, cy + 120);
  brush.vertex(cx - 85, cy + 150);
  brush.vertex(cx - 40, cy + 140);
  brush.vertex(cx - 2, cy + 112);
  brush.endShape(CLOSE);
  brush.beginShape(0.5);
  brush.vertex(cx + 5, cy + 130);
  brush.vertex(cx + 55, cy + 150);
  brush.vertex(cx + 80, cy + 182);
  brush.vertex(cx + 35, cy + 170);
  brush.vertex(cx + 3, cy + 147);
  brush.endShape(CLOSE);

  // ---- petals: two translucent washes ----
  const nP = 16;
  for (let pass = 0; pass < 2; pass++) {
    brush.pick("marker2");
    brush.noStroke();
    brush.fill(pass === 0 ? "orchid" : "magenta", pass === 0 ? 60 : 85);
    brush.bleed(pass === 0 ? 0.4 : 0.25, "out");
    brush.fillTexture(0.4, 0.5);
    const rot = pass === 0 ? 0 : 360 / nP / 2;
    for (let i = 0; i < nP; i++) {
      const a = rot + i * (360 / nP);
      const len = 105 + 12 * sin(i * 47);
      const wid = 22 + 5 * sin(i * 31);
      const tipX = cx + cos(a) * len;
      const tipY = cy + sin(a) * len;
      const b1a = a - 90, b2a = a + 90;
      const bx1 = cx + cos(a) * len * 0.35 + cos(b1a) * wid * 0.7;
      const by1 = cy + sin(a) * len * 0.35 + sin(b1a) * wid * 0.7;
      const bx2 = cx + cos(a) * len * 0.35 + cos(b2a) * wid * 0.7;
      const by2 = cy + sin(a) * len * 0.35 + sin(b2a) * wid * 0.7;
      // clockwise polygon
      brush.beginShape(0.55);
      brush.vertex(bx1, by1);
      brush.vertex(lerp(bx1, tipX, 0.6) + cos(b1a) * wid * 0.35,
                   lerp(by1, tipY, 0.6) + sin(b1a) * wid * 0.35);
      brush.vertex(tipX, tipY);
      brush.vertex(lerp(bx2, tipX, 0.6) + cos(b2a) * wid * 0.35,
                   lerp(by2, tipY, 0.6) + sin(b2a) * wid * 0.35);
      brush.vertex(bx2, by2);
      brush.vertex(cx + cos(a) * 14, cy + sin(a) * 14);
      brush.endShape(CLOSE);
    }
  }

  // ---- flower center ----
  brush.pick("marker2");
  brush.noStroke();
  brush.fill("goldenrod", 130);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.7, 0.3);
  brush.circle(cx, cy, 44);
  brush.fill("darkorange", 90);
  brush.bleed(0.2, "in");
  brush.circle(cx, cy, 28);

  // ---- soft ink outlines: broken petal edges ----
  brush.pick("cpencil");
  brush.strokeWeight(0.5);
  brush.stroke("indigo", 120);
  brush.noFill();
  for (let i = 0; i < nP; i++) {
    const a = i * (360 / nP) + 10;
    const len = 105 + 12 * sin(i * 47);
    if (i % 3 === 2) continue; // keep broken
    const tipX = cx + cos(a) * len, tipY = cy + sin(a) * len;
    const midX = cx + cos(a) * len * 0.55, midY = cy + sin(a) * len * 0.55;
    brush.spline([[midX, midY], [tipX, tipY]], 0.4);
  }

  // ---- center outline + dots ----
  brush.pick("rotring");
  brush.strokeWeight(0.5);
  brush.stroke("saddlebrown", 140);
  brush.circle(cx, cy, 46);

  brush.pick("spray");
  brush.stroke("sienna", 90);
  brush.strokeWeight(0.4);
  for (let i = 0; i < 14; i++) {
    const a = i * 25.7, r = 6 + (i % 4) * 4;
    brush.line(cx + cos(a) * r, cy + sin(a) * r,
               cx + cos(a) * (r + 3), cy + sin(a) * (r + 3));
  }

  // ---- leaf veins ----
  brush.pick("cpencil");
  brush.strokeWeight(0.4);
  brush.stroke("darkgreen", 110);
  brush.line(cx - 10, cy + 100, cx - 70, cy + 135);
  brush.line(cx + 10, cy + 135, cx + 65, cy + 162);

  // ---- soft background wash ----
  brush.pick("marker2");
  brush.noStroke();
  brush.fill("lavenderblush", 40);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.3, 0.6);
  brush.circle(cx, cy + 30, 330);
}