function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(246, 243, 235);
  brush.load();
  brush.seed(7);

  const PAPER_LIGHT = [214, 236, 246];
  const BASE = [143, 190, 220];
  const MID  = [96, 150, 195];
  const DEEP = [58, 105, 155];
  const SHADE= [40, 78, 122];
  const HI   = [222, 242, 250];
  const STEM = [122, 96, 62];

  // ---------- soft under-wash behind the whole bunch ----------
  brush.pick("marker2");
  brush.strokeWeight(1.1);
  brush.noStroke();
  brush.field("curved");
  brush.fill(PAPER_LIGHT[0], PAPER_LIGHT[1], PAPER_LIGHT[2], 70);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.75, 0.45);
  brush.beginShape(0.55);
  brush.vertex(-72, -92);
  brush.vertex(-12, -104);
  brush.vertex(52, -90);
  brush.vertex(74, -50);
  brush.vertex(64, -6);
  brush.vertex(46, 38);
  brush.vertex(18, 76);
  brush.vertex(-8, 98);
  brush.vertex(-38, 80);
  brush.vertex(-60, 42);
  brush.vertex(-74, 2);
  brush.vertex(-80, -44);
  brush.endShape(CLOSE);
  brush.noField();

  // second, deeper pooling wash behind lower half of bunch
  brush.noStroke();
  brush.fill(MID[0], MID[1], MID[2], 78);
  brush.bleed(0.38, "out");
  brush.fillTexture(0.8, 0.5);
  brush.beginShape(0.55);
  brush.vertex(-58, -34);
  brush.vertex(-4, -44);
  brush.vertex(48, -30);
  brush.vertex(60, 4);
  brush.vertex(40, 46);
  brush.vertex(10, 84);
  brush.vertex(-16, 94);
  brush.vertex(-44, 58);
  brush.vertex(-62, 16);
  brush.endShape(CLOSE);

  // ---------- one grape: base glaze + deep crescent + highlight ----------
  function grape(cx, cy, r, baseO, deepO, hiO, deepCol) {
    // base translucent glaze
    brush.pick("marker2");
    brush.strokeWeight(1.0);
    brush.noStroke();
    brush.fill(BASE[0], BASE[1], BASE[2], baseO);
    brush.bleed(0.34, "out");
    brush.fillTexture(0.72, 0.48);
    brush.beginShape(0.5);
    for (let a = 0; a <= 360; a += 30) {
      const w = 1 + 0.05 * sin(a * 3 + cx);
      brush.vertex(cx + cos(a) * r * w, cy + sin(a) * r * w);
    }
    brush.endShape(CLOSE);

    // deeper crescent glaze pooling on the lower-right
    brush.noStroke();
    brush.fill(deepCol[0], deepCol[1], deepCol[2], deepO);
    brush.bleed(0.3, "out");
    brush.fillTexture(0.78, 0.52);
    brush.beginShape(0.5);
    const dx = r * 0.16, dy = r * 0.16;
    for (let a = -15; a <= 150; a += 25) {
      brush.vertex(cx + dx + cos(a) * r * 0.92, cy + dy + sin(a) * r * 0.92);
    }
    for (let a = 150; a >= -15; a -= 25) {
      brush.vertex(cx + dx + cos(a) * r * 0.42, cy + dy + sin(a) * r * 0.42);
    }
    brush.endShape(CLOSE);

    // small wet highlight upper-left
    brush.noStroke();
    brush.fill(HI[0], HI[1], HI[2], hiO);
    brush.bleed(0.26, "out");
    brush.fillTexture(0.85, 0.5);
    brush.beginShape(0.45);
    brush.vertex(cx - r * 0.42, cy - r * 0.5);
    brush.vertex(cx - r * 0.05, cy - r * 0.55);
    brush.vertex(cx + r * 0.12, cy - r * 0.28);
    brush.vertex(cx - r * 0.05, cy - r * 0.08);
    brush.vertex(cx - r * 0.38, cy - r * 0.2);
    brush.endShape(CLOSE);

    // faint reflected light along bottom rim of the crescent
    brush.noStroke();
    brush.fill(HI[0], HI[1], HI[2], Math.round(hiO * 0.55));
    brush.bleed(0.28, "out");
    brush.fillTexture(0.85, 0.5);
    brush.beginShape(0.5);
    brush.vertex(cx + dx + cos(148) * r * 0.7, cy + dy + sin(148) * r * 0.7);
    brush.vertex(cx + dx + cos(112) * r * 0.82, cy + dy + sin(112) * r * 0.82);
    brush.vertex(cx + dx + cos(76) * r * 0.8, cy + dy + sin(76) * r * 0.8);
    brush.vertex(cx + dx + cos(52) * r * 0.68, cy + dy + sin(52) * r * 0.68);
    brush.vertex(cx + dx + cos(38) * r * 0.5, cy + dy + sin(38) * r * 0.5);
    brush.vertex(cx + dx + cos(52) * r * 0.42, cy + dy + sin(52) * r * 0.42);
    brush.vertex(cx + dx + cos(84) * r * 0.46, cy + dy + sin(84) * r * 0.46);
    brush.vertex(cx + dx + cos(116) * r * 0.44, cy + dy + sin(116) * r * 0.44);
    brush.endShape(CLOSE);
  }

  // ---------- the bunch ----------
  // top row
  grape(-56, -44, 26, 96, 112, 128, MID);
  grape(-15, -52, 27, 92, 110, 124, MID);
  grape(26, -46, 26, 96, 112, 128, MID);
  grape(60, -36, 24, 100, 116, 126, MID);
  // second row
  grape(-38, -6, 27, 90, 108, 122, MID);
  grape(2, -12, 28, 88, 106, 120, MID);
  grape(40, -4, 26, 94, 110, 124, MID);
  // third row
  grape(-20, 34, 26, 88, 106, 120, DEEP);
  grape(18, 30, 26, 90, 108, 122, DEEP);
  // bottom grape
  grape(-2, 68, 24, 86, 106, 120, DEEP);

  // ---------- final glaze: cool shadow pooling across the bunch ----------
  brush.pick("marker2");
  brush.strokeWeight(1.0);
  brush.noStroke();
  brush.fill(SHADE[0], SHADE[1], SHADE[2], 62);
  brush.bleed(0.36, "out");
  brush.fillTexture(0.8, 0.5);
  brush.beginShape(0.55);
  brush.vertex(-46, -18);
  brush.vertex(2, -26);
  brush.vertex(44, -16);
  brush.vertex(52, 14);
  brush.vertex(30, 50);
  brush.vertex(2, 82);
  brush.vertex(-20, 88);
  brush.vertex(-40, 54);
  brush.vertex(-54, 16);
  brush.endShape(CLOSE);

  // tiny warm core shadow just under the bottom grape
  brush.noStroke();
  brush.fill(SHADE[0], SHADE[1], SHADE[2], 74);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.82, 0.52);
  brush.beginShape(0.5);
  brush.vertex(-14, 66);
  brush.vertex(4, 60);
  brush.vertex(16, 70);
  brush.vertex(6, 88);
  brush.vertex(-10, 86);
  brush.endShape(CLOSE);

  // ---------- sparse broken pencil contours ----------
  brush.pick("cpencil");
  brush.strokeWeight(0.9);
  brush.stroke(58, 86, 118, 150);
  brush.line(-56, -44, -44, -68);
  brush.line(-15, -52, -12, -78);
  brush.line(26, -46, 32, -70);
  brush.stroke(58, 86, 118, 120);
  brush.line(60, -36, 70, -54);
  brush.line(-38, -6, -50, 10);
  brush.line(40, -4, 54, 8);
  brush.line(-2, 68, -4, 90);
  brush.stroke(58, 86, 118, 100);
  brush.line(-20, 34, -32, 48);
  brush.line(18, 30, 30, 44);

  // ---------- stem ----------
  brush.pick("pen");
  brush.strokeWeight(1.0);
  brush.stroke(STEM[0], STEM[1], STEM[2], 190);
  brush.line(-12, -78, -6, -102);
  brush.line(-6, -102, 4, -112);
  brush.stroke(STEM[0], STEM[1], STEM[2], 150);
  brush.line(4, -112, 14, -114);
  // little forked stem stub
  brush.line(-6, -102, -14, -110);
}