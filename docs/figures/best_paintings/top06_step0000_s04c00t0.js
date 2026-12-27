function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(245, 240, 230);
  brush.load();
  brush.seed(7431);

  // ---- soft background wash ----
  brush.pick("marker2");
  brush.strokeWeight(0.2);
  brush.noStroke();
  brush.fill(230, 225, 210, 50);
  brush.bleed(0.35, "out");
  brush.beginShape(0.6);
  brush.vertex(-260, -240);
  brush.vertex(255, -255);
  brush.vertex(260, 100);
  brush.vertex(180, 200);
  brush.vertex(40, 260);
  brush.vertex(-140, 250);
  brush.vertex(-250, 160);
  brush.vertex(-262, -60);
  brush.endShape(CLOSE);

  // ---- leaves: two long tapering blades ----
  brush.pick("marker");
  brush.noStroke();
  // left leaf
  brush.fill(90, 130, 70, 90);
  brush.bleed(0.3, "out");
  brush.beginShape(0.4);
  brush.vertex(-150, 260);
  brush.vertex(-90, 40);
  brush.vertex(-30, -110);
  brush.vertex(-38, -112);
  brush.vertex(-110, 20);
  brush.vertex(-175, 250);
  brush.endShape(CLOSE);
  // right leaf
  brush.fill(110, 150, 80, 80);
  brush.beginShape(0.4);
  brush.vertex(140, 260);
  brush.vertex(70, 30);
  brush.vertex(20, -100);
  brush.vertex(30, -104);
  brush.vertex(100, 10);
  brush.vertex(170, 255);
  brush.endShape(CLOSE);

  // ---- stem ----
  brush.fill(100, 140, 75, 100);
  brush.bleed(0.25, "in");
  brush.beginShape(0.5);
  brush.vertex(-10, 260);
  brush.vertex(-4, 60);
  brush.vertex(-2, -60);
  brush.vertex(8, -60);
  brush.vertex(10, 60);
  brush.vertex(16, 258);
  brush.endShape(CLOSE);

  // ---- FALLS: three large drooping crimson petals ----
  brush.pick("marker2");
  brush.noStroke();

  // left fall
  brush.fill(190, 25, 55, 90);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.5, 0.4);
  brush.beginShape(0.55);
  brush.vertex(-5, -20);
  brush.vertex(-70, 10);
  brush.vertex(-125, 90);
  brush.vertex(-140, 160);
  brush.vertex(-110, 165);
  brush.vertex(-60, 110);
  brush.vertex(-15, 45);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // right fall
  brush.fill(200, 30, 60, 85);
  brush.bleed(0.4, "out");
  brush.fillTexture(0.5, 0.4);
  brush.beginShape(0.55);
  brush.vertex(10, -15);
  brush.vertex(75, 15);
  brush.vertex(128, 95);
  brush.vertex(142, 165);
  brush.vertex(112, 168);
  brush.vertex(62, 112);
  brush.vertex(18, 48);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // center fall
  brush.fill(215, 35, 65, 110);
  brush.bleed(0.35, "out");
  brush.fillTexture(0.4, 0.3);
  brush.beginShape(0.5);
  brush.vertex(-12, -10);
  brush.vertex(-28, 60);
  brush.vertex(-20, 130);
  brush.vertex(-2, 178);
  brush.vertex(18, 128);
  brush.vertex(26, 55);
  brush.vertex(12, -8);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // ---- STANDARDS: three upright petals ----
  // left standard
  brush.fill(220, 40, 70, 95);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.5, 0.35);
  brush.beginShape(0.5);
  brush.vertex(-8, -70);
  brush.vertex(-70, -130);
  brush.vertex(-115, -200);
  brush.vertex(-95, -218);
  brush.vertex(-40, -175);
  brush.vertex(-2, -110);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // right standard
  brush.fill(215, 40, 75, 90);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.5, 0.35);
  brush.beginShape(0.5);
  brush.vertex(12, -72);
  brush.vertex(72, -135);
  brush.vertex(112, -205);
  brush.vertex(92, -220);
  brush.vertex(38, -178);
  brush.vertex(4, -112);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // center standard
  brush.fill(235, 50, 85, 115);
  brush.bleed(0.35, "out");
  brush.fillTexture(0.4, 0.3);
  brush.beginShape(0.55);
  brush.vertex(-14, -95);
  brush.vertex(-10, -170);
  brush.vertex(0, -232);
  brush.vertex(12, -168);
  brush.vertex(16, -95);
  brush.endShape(CLOSE);
  brush.fillTexture(0, 0);

  // ---- deeper pooling in petal hearts (wet-on-wet darker bleed) ----
  brush.pick("marker");
  brush.noStroke();
  brush.fill(130, 10, 35, 100);
  brush.bleed(0.45, "out");
  brush.circle(-8, 0, 42);
  brush.circle(12, -5, 34);
  brush.circle(2, 70, 26);

  // ---- golden beard hints on falls ----
  brush.fill(230, 170, 60, 90);
  brush.bleed(0.3, "in");
  brush.circle(-95, 120, 26);
  brush.circle(98, 124, 24);
  brush.circle(0, 140, 18);

  // ---- broken pencil accents ----
  brush.pick("cpencil");
  brush.stroke(80, 15, 35);
  brush.strokeWeight(0.6);
  brush.noFill();
  brush.line(-115, -195, -45, -128);
  brush.line(108, -200, 42, -132);
  brush.line(-3, -225, 5, -160);
  brush.line(-130, 150, -75, 95);
  brush.line(132, 155, 70, 100);

  // ---- stem lines ----
  brush.stroke(70, 110, 55);
  brush.line(-4, 250, 0, 40);
  brush.line(8, 245, 6, -30);
}