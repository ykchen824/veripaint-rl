function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(247, 243, 234);
  brush.load();
  brush.seed(7);

  const sepiaDark = "#6b4a2f";
  const sepiaMid  = "#8a6238";
  const sepiaLite = "#b08d5f";
  const sepiaPale = "#d6bd94";

  // ---------- soft background wash (very light, mostly paper) ----------
  brush.pick("marker2");
  brush.strokeWeight(0.4);
  brush.noStroke();
  brush.fill(sepiaPale, 45);
  brush.bleed(0.35, "out");
  brush.fillTexture(0.5, 0.7);
  brush.beginShape(0.4);
  brush.vertex(-230, -200);
  brush.vertex(40, -225);
  brush.vertex(90, -140);
  brush.vertex(60, -40);
  brush.vertex(-80, -10);
  brush.vertex(-200, -60);
  brush.endShape(CLOSE);

  // ---------- stem ----------
  brush.pick("marker2");
  brush.strokeWeight(0.3);
  brush.noStroke();
  brush.fill(sepiaMid, 95);
  brush.bleed(0.25, "out");
  brush.fillTexture(0.55, 0.6);
  brush.beginShape(0.3);
  brush.vertex(-6, -40);
  brush.vertex(-3, 60);
  brush.vertex(2, 150);
  brush.vertex(9, 152);
  brush.vertex(5, 60);
  brush.vertex(7, -38);
  brush.endShape(CLOSE);

  // stem shadow side
  brush.fill(sepiaDark, 70);
  brush.bleed(0.2, "in");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.3);
  brush.vertex(4, -36);
  brush.vertex(6, 60);
  brush.vertex(9, 150);
  brush.vertex(12, 150);
  brush.vertex(9, 58);
  brush.vertex(9, -36);
  brush.endShape(CLOSE);

  // ---------- left leaf ----------
  brush.pick("marker2");
  brush.strokeWeight(0.3);
  brush.noStroke();
  brush.fill(sepiaMid, 85);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.5, 0.65);
  brush.beginShape(0.35);
  brush.vertex(-2, 30);
  brush.vertex(-40, 60);
  brush.vertex(-70, 105);
  brush.vertex(-74, 140);
  brush.vertex(-45, 125);
  brush.vertex(-14, 90);
  brush.vertex(-1, 55);
  brush.endShape(CLOSE);

  // leaf darker edge wash
  brush.fill(sepiaDark, 60);
  brush.bleed(0.25, "in");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.35);
  brush.vertex(-30, 68);
  brush.vertex(-58, 100);
  brush.vertex(-66, 130);
  brush.vertex(-46, 118);
  brush.vertex(-18, 88);
  brush.vertex(-8, 66);
  brush.endShape(CLOSE);

  // ---------- right leaf ----------
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(sepiaLite, 80);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.5, 0.65);
  brush.beginShape(0.35);
  brush.vertex(4, 45);
  brush.vertex(42, 75);
  brush.vertex(66, 118);
  brush.vertex(64, 148);
  brush.vertex(36, 132);
  brush.vertex(10, 98);
  brush.vertex(1, 66);
  brush.endShape(CLOSE);

  brush.fill(sepiaMid, 55);
  brush.bleed(0.25, "in");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.35);
  brush.vertex(26, 84);
  brush.vertex(52, 114);
  brush.vertex(56, 138);
  brush.vertex(38, 124);
  brush.vertex(16, 96);
  brush.vertex(10, 80);
  brush.endShape(CLOSE);

  // ---------- tulip head: three petals ----------
  // back petal (lightest)
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(sepiaPale, 110);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.45, 0.7);
  brush.beginShape(0.4);
  brush.vertex(-10, -140);
  brush.vertex(-42, -110);
  brush.vertex(-40, -70);
  brush.vertex(-12, -44);
  brush.vertex(14, -46);
  brush.vertex(38, -72);
  brush.vertex(36, -112);
  brush.vertex(8, -140);
  brush.endShape(CLOSE);

  // left front petal
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(sepiaMid, 120);
  brush.bleed(0.28, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.4);
  brush.vertex(-8, -138);
  brush.vertex(-52, -118);
  brush.vertex(-46, -66);
  brush.vertex(-14, -42);
  brush.vertex(-4, -80);
  brush.vertex(-8, -120);
  brush.endShape(CLOSE);

  // left petal inner shadow
  brush.fill(sepiaDark, 75);
  brush.bleed(0.22, "in");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.4);
  brush.vertex(-30, -112);
  brush.vertex(-38, -74);
  brush.vertex(-18, -50);
  brush.vertex(-10, -84);
  brush.vertex(-14, -114);
  brush.endShape(CLOSE);

  // right front petal
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(sepiaLite, 120);
  brush.bleed(0.28, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.4);
  brush.vertex(10, -138);
  brush.vertex(50, -120);
  brush.vertex(44, -66);
  brush.vertex(12, -42);
  brush.vertex(4, -82);
  brush.vertex(8, -120);
  brush.endShape(CLOSE);

  // right petal inner shadow
  brush.fill(sepiaMid, 70);
  brush.bleed(0.22, "in");
  brush.fillTexture(0.6, 0.5);
  brush.beginShape(0.4);
  brush.vertex(28, -112);
  brush.vertex(34, -74);
  brush.vertex(16, -50);
  brush.vertex(8, -86);
  brush.vertex(12, -114);
  brush.endShape(CLOSE);

  // central pooling of pigment at flower base
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(sepiaDark, 90);
  brush.bleed(0.3, "out");
  brush.fillTexture(0.65, 0.55);
  brush.beginShape(0.4);
  brush.vertex(-14, -52);
  brush.vertex(-4, -40);
  brush.vertex(8, -42);
  brush.vertex(12, -54);
  brush.vertex(2, -62);
  brush.vertex(-10, -60);
  brush.endShape(CLOSE);

  // ---------- sparse broken pencil accents ----------
  brush.pick("cpencil");
  brush.strokeWeight(0.5);
  brush.stroke(sepiaDark);
  brush.noFill();
  brush.bleed(0.1, "out");
  // petal edges, broken
  brush.line(-52, -116, -46, -92);
  brush.line(-46, -66, -16, -44);
  brush.line(50, -118, 44, -90);
  brush.line(44, -68, 14, -44);
  brush.line(-8, -136, -20, -126);
  brush.line(10, -136, 24, -127);
  // stem hint
  brush.line(-4, 20, -3, 58);
  brush.line(3, 96, 5, 140);
  // leaf edge hints
  brush.line(-58, 96, -70, 128);
  brush.line(40, 80, 60, 116);

  brush.noStroke();
  brush.noHatch();
  brush.noField();
}