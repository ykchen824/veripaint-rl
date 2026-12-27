// Blue violet hot air balloon — wet-on-wet watercolor wash
function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(247, 244, 238);
  brush.load();
  brush.seed(7);

  // ---------- soft sky wash behind the balloon ----------
  brush.pick("marker2");
  brush.strokeWeight(2.2);
  brush.stroke(219, 216, 224);
  brush.fill(206, 202, 226, 90);
  brush.bleed(0.42, "out");
  brush.fillTexture(0.72, 0.5);
  brush.beginShape(0.6);
  brush.vertex(-150, -140);
  brush.vertex(-60, -168);
  brush.vertex(40, -172);
  brush.vertex(120, -150);
  brush.vertex(152, -96);
  brush.vertex(158, -20);
  brush.vertex(140, 50);
  brush.vertex(96, 100);
  brush.vertex(30, 128);
  brush.vertex(-52, 124);
  brush.vertex(-116, 92);
  brush.vertex(-152, 34);
  brush.vertex(-158, -46);
  brush.endShape(CLOSE);

  // ---------- balloon envelope: deep violet wash ----------
  brush.pick("marker");
  brush.strokeWeight(2.0);
  brush.stroke(122, 96, 176);
  brush.fill(104, 74, 168, 150);
  brush.bleed(0.38, "out");
  brush.fillTexture(0.66, 0.55);
  brush.beginShape(0.55);
  brush.vertex(0, -148);
  brush.vertex(38, -136);
  brush.vertex(66, -108);
  brush.vertex(82, -70);
  brush.vertex(86, -30);
  brush.vertex(78, 8);
  brush.vertex(62, 42);
  brush.vertex(44, 68);
  brush.vertex(28, 86);
  brush.vertex(-28, 86);
  brush.vertex(-44, 68);
  brush.vertex(-62, 42);
  brush.vertex(-78, 8);
  brush.vertex(-86, -30);
  brush.vertex(-82, -70);
  brush.vertex(-66, -108);
  brush.vertex(-38, -136);
  brush.endShape(CLOSE);

  // ---------- lighter blue-violet wet pool, upper left ----------
  brush.pick("marker2");
  brush.strokeWeight(1.6);
  brush.stroke(140, 122, 200);
  brush.fill(138, 118, 204, 118);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.74, 0.62);
  brush.beginShape(0.6);
  brush.vertex(-2, -142);
  brush.vertex(34, -132);
  brush.vertex(56, -108);
  brush.vertex(64, -74);
  brush.vertex(52, -48);
  brush.vertex(24, -58);
  brush.vertex(-6, -78);
  brush.vertex(-26, -102);
  brush.vertex(-24, -126);
  brush.endShape(CLOSE);

  // ---------- indigo shadow pool, lower right ----------
  brush.pick("marker");
  brush.strokeWeight(1.6);
  brush.stroke(88, 66, 138);
  brush.fill(84, 60, 140, 132);
  brush.bleed(0.4, "in");
  brush.fillTexture(0.7, 0.58);
  brush.beginShape(0.58);
  brush.vertex(30, 4);
  brush.vertex(60, -8);
  brush.vertex(80, 6);
  brush.vertex(74, 34);
  brush.vertex(56, 58);
  brush.vertex(34, 76);
  brush.vertex(14, 82);
  brush.vertex(6, 58);
  brush.vertex(14, 30);
  brush.endShape(CLOSE);

  // ---------- pale highlight bloom, upper right ----------
  brush.pick("marker2");
  brush.strokeWeight(1.4);
  brush.stroke(178, 164, 218);
  brush.fill(176, 162, 220, 110);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.78, 0.66);
  brush.beginShape(0.6);
  brush.vertex(16, -122);
  brush.vertex(44, -112);
  brush.vertex(60, -92);
  brush.vertex(62, -66);
  brush.vertex(44, -58);
  brush.vertex(22, -72);
  brush.vertex(8, -96);
  brush.endShape(CLOSE);

  // ---------- soft vertical gore hints (sparse, broken) ----------
  brush.pick("cpencil");
  brush.strokeWeight(1.1);
  brush.stroke(96, 74, 150);
  brush.line(-34, -120, -52, -52);
  brush.line(-56, -30, -46, 30);
  brush.line(-30, 52, -22, 74);
  brush.line(34, -118, 52, -50);
  brush.line(56, -28, 46, 32);
  brush.line(30, 54, 22, 74);

  // ---------- skirt / mouth of the balloon ----------
  brush.pick("marker2");
  brush.strokeWeight(1.5);
  brush.stroke(104, 82, 158);
  brush.fill(112, 88, 166, 140);
  brush.bleed(0.34, "out");
  brush.fillTexture(0.7, 0.58);
  brush.beginShape(0.5);
  brush.vertex(-28, 86);
  brush.vertex(-20, 100);
  brush.vertex(-10, 108);
  brush.vertex(10, 108);
  brush.vertex(20, 100);
  brush.vertex(28, 86);
  brush.vertex(12, 90);
  brush.vertex(-12, 90);
  brush.endShape(CLOSE);

  // ---------- ropes ----------
  brush.pick("cpencil");
  brush.strokeWeight(1.0);
  brush.stroke(92, 78, 124);
  brush.line(-13, 108, -18, 134);
  brush.line(13, 108, 18, 134);

  // ---------- wicker basket ----------
  brush.pick("marker2");
  brush.strokeWeight(1.4);
  brush.stroke(122, 96, 142);
  brush.fill(134, 104, 152, 138);
  brush.bleed(0.34, "out");
  brush.fillTexture(0.7, 0.56);
  brush.beginShape(0.5);
  brush.vertex(-21, 134);
  brush.vertex(21, 134);
  brush.vertex(18, 158);
  brush.vertex(-18, 158);
  brush.endShape(CLOSE);

  // basket shading pool
  brush.pick("marker");
  brush.strokeWeight(1.2);
  brush.stroke(104, 80, 128);
  brush.fill(106, 80, 130, 118);
  brush.bleed(0.36, "in");
  brush.fillTexture(0.72, 0.6);
  brush.beginShape(0.5);
  brush.vertex(-2, 138);
  brush.vertex(16, 138);
  brush.vertex(14, 154);
  brush.vertex(-4, 154);
  brush.endShape(CLOSE);

  // ---------- loose contour accents (broken pencil) ----------
  brush.pick("cpencil");
  brush.strokeWeight(1.2);
  brush.stroke(84, 62, 138);
  brush.line(-38, -134, -6, -146);
  brush.line(10, -146, 40, -132);
  brush.line(-82, -52, -78, -8);
  brush.line(80, -50, 76, -6);
  brush.line(-60, 44, -40, 66);
  brush.line(42, 66, 60, 44);
  brush.line(-16, 88, 14, 88);

  // ---------- drifting color blooms in the sky ----------
  brush.pick("marker2");
  brush.strokeWeight(1.3);
  brush.stroke(168, 156, 210);
  brush.fill(164, 150, 208, 96);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.78, 0.66);
  brush.beginShape(0.6);
  brush.vertex(-128, -84);
  brush.vertex(-108, -96);
  brush.vertex(-88, -86);
  brush.vertex(-92, -64);
  brush.vertex(-114, -60);
  brush.endShape(CLOSE);

  brush.pick("marker2");
  brush.strokeWeight(1.3);
  brush.stroke(172, 160, 214);
  brush.fill(168, 154, 212, 92);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.78, 0.66);
  brush.beginShape(0.6);
  brush.vertex(104, 62);
  brush.vertex(124, 52);
  brush.vertex(140, 66);
  brush.vertex(132, 86);
  brush.vertex(110, 84);
  brush.endShape(CLOSE);

  brush.pick("marker2");
  brush.strokeWeight(1.3);
  brush.stroke(176, 164, 216);
  brush.fill(172, 158, 214, 88);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.78, 0.66);
  brush.beginShape(0.6);
  brush.vertex(-118, 56);
  brush.vertex(-98, 48);
  brush.vertex(-84, 62);
  brush.vertex(-94, 80);
  brush.vertex(-114, 76);
  brush.endShape(CLOSE);

  // ---------- faint ground shadow wash under basket ----------
  brush.pick("marker2");
  brush.strokeWeight(1.3);
  brush.stroke(158, 146, 196);
  brush.fill(152, 138, 194, 86);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.78, 0.66);
  brush.beginShape(0.6);
  brush.vertex(-34, 172);
  brush.vertex(0, 166);
  brush.vertex(36, 172);
  brush.vertex(24, 182);
  brush.vertex(-14, 182);
  brush.endShape(CLOSE);
}