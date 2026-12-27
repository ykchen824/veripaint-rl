// "Blue Violet Grapes" — wet-on-wet watercolor wash study
function setup() {
  createCanvas(512, 512, WEBGL);
  angleMode(DEGREES);
  background(246, 243, 236);
  brush.load();
  brush.seed(20240714);

  // ---------------- palette ----------------
  const violetDeep = "#463a8c";
  const violetMid  = "#5b4daa";
  const violetSoft = "#6f5fc2";
  const violetHaze = "#8a7cd4";
  const bloomLight = "#a99ae0";
  const leafGreen  = "#7d8f6c";
  const stemBrown  = "#6d5b45";

  // ---------------- soft background pooling wash (wet-on-wet halo) ----------------
  brush.pick("marker2");
  brush.strokeWeight(1.1);
  brush.noStroke();
  brush.fill(violetHaze, 72);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.35, 0.55);
  brush.beginShape(0.85);
  brush.vertex(-62, -108);
  brush.vertex(-8, -122);
  brush.vertex(46, -110);
  brush.vertex(66, -66);
  brush.vertex(70, -14);
  brush.vertex(56, 44);
  brush.vertex(38, 96);
  brush.vertex(8, 122);
  brush.vertex(-28, 110);
  brush.vertex(-50, 66);
  brush.vertex(-66, 16);
  brush.vertex(-70, -40);
  brush.endShape(CLOSE);

  // a second, warmer pooling bloom bleeding into the first
  brush.fill(violetSoft, 58);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.4, 0.6);
  brush.beginShape(0.9);
  brush.vertex(-44, -88);
  brush.vertex(10, -100);
  brush.vertex(52, -74);
  brush.vertex(58, -16);
  brush.vertex(44, 46);
  brush.vertex(22, 94);
  brush.vertex(-10, 108);
  brush.vertex(-38, 72);
  brush.vertex(-52, 18);
  brush.vertex(-52, -40);
  brush.endShape(CLOSE);

  // ---------------- grape helper: one translucent wash bead ----------------
  function grape(x, y, r, col, op) {
    brush.pick("marker2");
    brush.strokeWeight(1.0);
    brush.noStroke();
    brush.fill(col, op);
    brush.bleed(0.38, "out");
    brush.fillTexture(0.5, 0.55);
    brush.circle(x, y, r);
  }

  // ---------------- the bunch: back row washes first ----------------
  grape(-38, -70, 27, violetSoft, 96);
  grape(38, -68, 27, violetSoft, 96);
  grape(-56, -30, 26, violetMid, 104);
  grape(56, -30, 26, violetMid, 104);
  grape(-19, -34, 27, violetSoft, 100);
  grape(19, -34, 27, violetSoft, 100);
  grape(0, -74, 27, violetMid, 106);

  // ---------------- middle rows, deeper pooling ----------------
  grape(-38, 8, 27, violetMid, 112);
  grape(38, 8, 27, violetMid, 112);
  grape(0, 6, 28, violetDeep, 118);
  grape(-19, 48, 27, violetDeep, 122);
  grape(19, 48, 27, violetDeep, 122);

  // ---------------- bottom bead, darkest pool ----------------
  grape(0, 86, 27, violetDeep, 130);

  // ---------------- wet-in-wet darker pooling across the bunch ----------------
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(violetDeep, 76);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.45, 0.6);
  brush.beginShape(0.9);
  brush.vertex(-30, 26);
  brush.vertex(-4, 18);
  brush.vertex(24, 26);
  brush.vertex(30, 58);
  brush.vertex(12, 88);
  brush.vertex(-8, 92);
  brush.vertex(-28, 62);
  brush.endShape(CLOSE);

  // ---------------- blooming highlights, upper-left of beads ----------------
  brush.pick("marker");
  brush.noStroke();
  brush.fill(bloomLight, 104);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.88);
  brush.vertex(-8, -88);
  brush.vertex(6, -90);
  brush.vertex(10, -78);
  brush.vertex(2, -68);
  brush.vertex(-10, -74);
  brush.endShape(CLOSE);

  brush.fill(bloomLight, 92);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.88);
  brush.vertex(-48, -44);
  brush.vertex(-34, -46);
  brush.vertex(-30, -36);
  brush.vertex(-40, -28);
  brush.vertex(-50, -34);
  brush.endShape(CLOSE);

  brush.fill(bloomLight, 88);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.88);
  brush.vertex(-28, 0);
  brush.vertex(-14, -2);
  brush.vertex(-10, 8);
  brush.vertex(-20, 16);
  brush.vertex(-30, 10);
  brush.endShape(CLOSE);

  brush.fill(bloomLight, 80);
  brush.bleed(0.44, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.88);
  brush.vertex(-9, 40);
  brush.vertex(4, 38);
  brush.vertex(8, 48);
  brush.vertex(-1, 57);
  brush.vertex(-12, 50);
  brush.endShape(CLOSE);

  // soft reflected bloom on the bottom bead
  brush.fill(bloomLight, 74);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.5, 0.6);
  brush.beginShape(0.88);
  brush.vertex(-10, 78);
  brush.vertex(3, 76);
  brush.vertex(7, 86);
  brush.vertex(-2, 95);
  brush.vertex(-13, 88);
  brush.endShape(CLOSE);

  // ---------------- leaf, wet wash with light hatch ----------------
  brush.pick("marker2");
  brush.strokeWeight(1.0);
  brush.noStroke();
  brush.fill(leafGreen, 126);
  brush.bleed(0.42, "out");
  brush.fillTexture(0.45, 0.58);
  brush.beginShape(0.82);
  brush.vertex(20, -104);
  brush.vertex(48, -122);
  brush.vertex(78, -118);
  brush.vertex(92, -96);
  brush.vertex(80, -74);
  brush.vertex(52, -68);
  brush.vertex(28, -80);
  brush.endShape(CLOSE);

  brush.pick("cpencil");
  brush.strokeWeight(0.85);
  brush.stroke("#5f7154");
  brush.noFill();
  brush.hatch(11, -32);
  brush.beginShape(0.7);
  brush.vertex(26, -98);
  brush.vertex(52, -104);
  brush.vertex(80, -96);
  brush.endShape();
  brush.noHatch();

  // ---------------- stem and tiny twig, sparse broken pencil ----------------
  brush.pick("cpencil");
  brush.strokeWeight(0.9);
  brush.stroke(stemBrown);
  brush.noFill();
  brush.beginShape(0.55);
  brush.vertex(2, -100);
  brush.vertex(4, -116);
  brush.vertex(2, -134);
  brush.vertex(6, -150);
  brush.endShape();

  brush.beginShape(0.55);
  brush.vertex(3, -112);
  brush.vertex(14, -120);
  brush.vertex(24, -122);
  brush.endShape();

  brush.beginShape(0.55);
  brush.vertex(3, -112);
  brush.vertex(-8, -122);
  brush.vertex(-16, -128);
  brush.endShape();

  brush.beginShape(0.55);
  brush.vertex(24, -122);
  brush.vertex(30, -112);
  brush.vertex(34, -104);
  brush.endShape();

  // tiny dry-brush accent at the stem cut
  brush.pick("rotring");
  brush.strokeWeight(0.8);
  brush.stroke(stemBrown);
  brush.line(0, -148, 10, -152);
  brush.line(3, -145, 9, -147);

  // ---------------- a few broken contour hints on outer beads ----------------
  brush.pick("cpencil");
  brush.strokeWeight(0.8);
  brush.stroke(violetDeep);
  brush.noFill();
  brush.beginShape(0.6);
  brush.vertex(-58, -38);
  brush.vertex(-52, -22);
  brush.vertex(-46, -8);
  brush.endShape();

  brush.beginShape(0.6);
  brush.vertex(46, -8);
  brush.vertex(52, -22);
  brush.vertex(58, -38);
  brush.endShape();

  brush.beginShape(0.6);
  brush.vertex(-10, 100);
  brush.vertex(0, 106);
  brush.vertex(10, 100);
  brush.endShape();

  // ---------------- final pale glaze binding the wash together ----------------
  brush.pick("marker2");
  brush.noStroke();
  brush.fill(violetHaze, 46);
  brush.bleed(0.46, "out");
  brush.fillTexture(0.4, 0.62);
  brush.beginShape(0.9);
  brush.vertex(-46, -62);
  brush.vertex(-4, -74);
  brush.vertex(40, -62);
  brush.vertex(52, -22);
  brush.vertex(42, 26);
  brush.vertex(26, 66);
  brush.vertex(2, 88);
  brush.vertex(-22, 70);
  brush.vertex(-40, 30);
  brush.vertex(-50, -18);
  brush.endShape(CLOSE);
}