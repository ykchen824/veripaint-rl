function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(245, 240, 228);
  brush.load();
  brush.seed(7);

  // ---------- soft background wash ----------
  brush.pick("marker2");
  brush.strokeWeight(0.6);
  brush.fill(232, 226, 205, 60);
  brush.bleed(0.35, "out");
  brush.fillTexture(0.3, 0.4);
  brush.beginShape(0.4);
  brush.vertex(-230, -220);
  brush.vertex(215, -235);
  brush.vertex(235, 210);
  brush.vertex(-220, 232);
  brush.endShape(CLOSE);

  // ---------- shadow under pear ----------
  brush.pick("marker2");
  brush.fill(150, 140, 105, 55);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.5, 0.5);
  brush.beginShape(0.5);
  brush.vertex(-70, 175);
  brush.vertex(-20, 195);
  brush.vertex(70, 185);
  brush.vertex(105, 168);
  brush.vertex(60, 152);
  brush.vertex(-40, 155);
  brush.endShape(CLOSE);

  // ---------- pear body: base olive wash ----------
  brush.pick("marker");
  brush.strokeWeight(0.8);
  brush.fill(148, 152, 78, 110);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.45, 0.35);
  // clockwise pear silhouette
  brush.beginShape(0.35);
  brush.vertex(0, -180);        // stem top area
  brush.vertex(18, -150);
  brush.vertex(28, -115);
  brush.vertex(48, -75);
  brush.vertex(72, -25);
  brush.vertex(80, 30);
  brush.vertex(70, 90);
  brush.vertex(40, 140);
  brush.vertex(0, 165);
  brush.vertex(-42, 138);
  brush.vertex(-70, 88);
  brush.vertex(-80, 30);
  brush.vertex(-72, -25);
  brush.vertex(-48, -75);
  brush.vertex(-28, -115);
  brush.vertex(-18, -150);
  brush.endShape(CLOSE);

  // ---------- warmer pooling wash on lower half ----------
  brush.pick("marker2");
  brush.fill(180, 168, 92, 85);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.55, 0.4);
  brush.beginShape(0.5);
  brush.vertex(50, -20);
  brush.vertex(74, 30);
  brush.vertex(62, 92);
  brush.vertex(30, 132);
  brush.vertex(-8, 152);
  brush.vertex(-46, 122);
  brush.vertex(-66, 78);
  brush.vertex(-70, 26);
  brush.vertex(-52, -18);
  brush.vertex(-10, 5);
  brush.endShape(CLOSE);

  // ---------- darker olive shading on right side ----------
  brush.pick("marker");
  brush.fill(96, 108, 52, 80);
  brush.bleed(0.35, "in");
  brush.fillTexture(0.5, 0.5);
  brush.beginShape(0.4);
  brush.vertex(30, -110);
  brush.vertex(52, -60);
  brush.vertex(70, -10);
  brush.vertex(72, 55);
  brush.vertex(52, 110);
  brush.vertex(20, 140);
  brush.vertex(38, 100);
  brush.vertex(52, 50);
  brush.vertex(50, -5);
  brush.vertex(36, -60);
  brush.endShape(CLOSE);

  // ---------- highlight wash upper-left ----------
  brush.pick("marker2");
  brush.fill(212, 214, 158, 90);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.4, 0.45);
  brush.beginShape(0.5);
  brush.vertex(-12, -130);
  brush.vertex(-32, -85);
  brush.vertex(-48, -40);
  brush.vertex(-46, 10);
  brush.vertex(-24, -20);
  brush.vertex(-14, -70);
  brush.endShape(CLOSE);

  // ---------- russet blush near base ----------
  brush.pick("marker2");
  brush.fill(170, 130, 70, 60);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.5);
  brush.vertex(40, 95);
  brush.vertex(22, 135);
  brush.vertex(-10, 152);
  brush.vertex(-38, 125);
  brush.vertex(-5, 118);
  brush.vertex(22, 105);
  brush.endShape(CLOSE);

  // ---------- stem ----------
  brush.pick("marker");
  brush.fill(92, 70, 44, 140);
  brush.bleed(0.2, "out");
  brush.fillTexture(0.4, 0.4);
  brush.beginShape(0.2);
  brush.vertex(-3, -168);
  brush.vertex(2, -208);
  brush.vertex(10, -212);
  brush.vertex(9, -170);
  brush.endShape(CLOSE);

  // ---------- little leaf ----------
  brush.pick("marker2");
  brush.fill(110, 130, 60, 110);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.45, 0.4);
  brush.beginShape(0.4);
  brush.vertex(8, -190);
  brush.vertex(48, -215);
  brush.vertex(86, -205);
  brush.vertex(60, -182);
  brush.vertex(20, -180);
  brush.endShape(CLOSE);

  // soft leaf vein
  brush.pick("cpencil");
  brush.stroke(80, 96, 44);
  brush.strokeWeight(0.4);
  brush.line(12, -188, 78, -204);

  // ---------- soft ink outlines: sparse & broken ----------
  brush.pick("pen");
  brush.stroke(58, 56, 44);
  brush.strokeWeight(0.5);
  // right contour of the body
  brush.line(48, -72, 72, -22);
  brush.line(76, 28, 68, 88);
  brush.line(38, 138, 2, 162);
  // left contour, more broken
  brush.line(-50, -70, -72, -22);
  brush.line(-78, 34, -66, 90);
  brush.line(-40, 136, -8, 158);
  // neck / shoulder hints
  brush.line(-20, -146, -8, -158);
  brush.line(16, -148, 26, -118);

  // faint contour suggestion inside the base
  brush.pick("cpencil");
  brush.stroke(88, 84, 60);
  brush.strokeWeight(0.35);
  brush.line(-30, 118, 28, 128);
  brush.line(44, 92, 20, 136);

  // ---------- speckles (pear lenticels) ----------
  brush.pick("spray");
  brush.stroke(96, 92, 58);
  brush.strokeWeight(0.3);
  for (let i = 0; i < 26; i++) {
    let a = random(-60, 240);
    let r = random(10, 68);
    let x = cos(a) * r * 0.9;
    let y = 45 + sin(a) * r;
    if (y > -60 && y < 150) {
      brush.line(x, y, x + random(-2, 2), y + random(-1, 2));
    }
  }

  brush.noStroke();
  brush.noFill();
}