function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(248, 243, 235);
  brush.load();
  brush.seed(7);

  // ---- soft ground shadow (one translucent wash) ----
  brush.pick("marker2");
  brush.strokeWeight(1.1);
  brush.stroke(214, 196, 182);
  brush.fill(216, 199, 185, 78);
  brush.bleed(0.45, "out");
  brush.fillTexture(0.7, 0.55);
  brush.beginShape(0.55);
  brush.vertex(-58, 96);
  brush.vertex(-20, 106);
  brush.vertex(28, 104);
  brush.vertex(56, 95);
  brush.vertex(44, 86);
  brush.vertex(2, 82);
  brush.vertex(-38, 85);
  brush.endShape(CLOSE);

  // ---- peach body: pale coral base wash ----
  brush.pick("marker");
  brush.strokeWeight(1.0);
  brush.stroke(226, 158, 132);
  brush.fill(240, 168, 140, 118);
  brush.bleed(0.36, "out");
  brush.fillTexture(0.68, 0.52);
  brush.beginShape(0.5);
  brush.vertex(-8, -88);
  brush.vertex(18, -80);
  brush.vertex(44, -62);
  brush.vertex(66, -34);
  brush.vertex(76, -2);
  brush.vertex(72, 30);
  brush.vertex(56, 58);
  brush.vertex(32, 78);
  brush.vertex(2, 86);
  brush.vertex(-28, 80);
  brush.vertex(-52, 62);
  brush.vertex(-68, 34);
  brush.vertex(-74, 0);
  brush.vertex(-66, -34);
  brush.vertex(-44, -62);
  brush.vertex(-20, -80);
  brush.endShape(CLOSE);

  // ---- deeper coral blush pooling on the right cheek ----
  brush.pick("marker2");
  brush.strokeWeight(1.0);
  brush.stroke(219, 128, 104);
  brush.fill(226, 132, 106, 138);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.62, 0.5);
  brush.beginShape(0.55);
  brush.vertex(20, -70);
  brush.vertex(46, -52);
  brush.vertex(64, -24);
  brush.vertex(70, 6);
  brush.vertex(62, 36);
  brush.vertex(44, 58);
  brush.vertex(20, 70);
  brush.vertex(8, 54);
  brush.vertex(16, 28);
  brush.vertex(20, 0);
  brush.vertex(14, -30);
  brush.vertex(6, -54);
  brush.endShape(CLOSE);

  // ---- warm glow near the cleft, left of the blush ----
  brush.pick("marker2");
  brush.strokeWeight(1.0);
  brush.stroke(232, 152, 124);
  brush.fill(236, 156, 126, 108);
  brush.bleed(0.42, "out");
  brush.fillTexture(0.66, 0.5);
  brush.beginShape(0.55);
  brush.vertex(-14, -66);
  brush.vertex(2, -58);
  brush.vertex(8, -34);
  brush.vertex(4, -8);
  brush.vertex(-4, 16);
  brush.vertex(-16, 34);
  brush.vertex(-30, 44);
  brush.vertex(-40, 28);
  brush.vertex(-38, 2);
  brush.vertex(-32, -26);
  brush.vertex(-26, -48);
  brush.endShape(CLOSE);

  // ---- sparse broken contour hints (pencil) ----
  brush.pick("cpencil");
  brush.strokeWeight(1.15);
  brush.stroke(176, 116, 96);
  brush.line(-6, -84, 2, -58);
  brush.line(1, -46, -3, -22);
  brush.line(-2, -10, 3, 14);
  brush.stroke(168, 108, 90);
  brush.line(40, 68, 22, 80);
  brush.line(-30, 74, -46, 62);

  // ---- leaf: soft green wash ----
  brush.pick("marker2");
  brush.strokeWeight(1.0);
  brush.stroke(140, 158, 118);
  brush.fill(150, 168, 126, 128);
  brush.bleed(0.38, "out");
  brush.fillTexture(0.64, 0.52);
  brush.beginShape(0.5);
  brush.vertex(4, -84);
  brush.vertex(26, -96);
  brush.vertex(50, -98);
  brush.vertex(66, -88);
  brush.vertex(58, -76);
  brush.vertex(36, -70);
  brush.vertex(14, -74);
  brush.endShape(CLOSE);

  // ---- leaf vein hint ----
  brush.pick("cpencil");
  brush.strokeWeight(1.05);
  brush.stroke(122, 142, 102);
  brush.line(10, -80, 56, -88);

  // ---- stem: short warm brown mark ----
  brush.pick("marker");
  brush.strokeWeight(1.0);
  brush.stroke(146, 100, 76);
  brush.fill(152, 106, 80, 150);
  brush.bleed(0.34, "out");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.4);
  brush.vertex(-8, -84);
  brush.vertex(-6, -100);
  brush.vertex(-1, -106);
  brush.vertex(4, -100);
  brush.vertex(5, -84);
  brush.vertex(0, -80);
  brush.endShape(CLOSE);
}