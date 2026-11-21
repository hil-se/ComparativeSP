"""Draw the four curves with the same geometry as manuscript Figure 6."""

from reportlab.lib.colors import HexColor, black
from reportlab.pdfgen import canvas


def draw_figure(curves, output):
    c = canvas.Canvas(str(output), invariant=1, pagesize=(600, 365))
    c.setTitle("Qwen3 pair-budget comparison")
    left, bottom, width, height = 64, 55, 510, 244
    xs = [1, 2, 3, 4, 5, 10]
    colors = {
        "Regression": "#555555",
        "LinearSVM": "#0072B2",
        "Hinge": "#D55E00",
        "Bradley-Terry": "#009E73",
    }

    def pos(k, v):
        return left + (k - 1) / 9 * width, bottom + (v - 0.32) / 0.08 * height

    def symbol(c, x, y, m):
        if m == "LinearSVM":
            c.circle(x, y, 3.5, stroke=1, fill=1)
        elif m == "Hinge":
            p = c.beginPath()
            p.moveTo(x, y + 4)
            p.lineTo(x - 4, y - 3)
            p.lineTo(x + 4, y - 3)
            p.close()
            c.drawPath(p, stroke=1, fill=1)
        elif m == "Bradley-Terry":
            c.rect(x - 3, y - 3, 6, 6, stroke=1, fill=1)

    for v in [0.32, 0.34, 0.36, 0.38, 0.40]:
        y = pos(1, v)[1]
        c.setStrokeColor(HexColor("#dddddd"))
        c.setLineWidth(0.6)
        c.line(left, y, left + width, y)
        c.setFillColor(black)
        c.setFont("Times-Roman", 12)
        c.drawRightString(left - 9, y - 4, f"{v:.2f}")
    for k in xs:
        x = pos(k, 0.32)[0]
        c.setStrokeColor(black)
        c.line(x, bottom, x, bottom - 4)
        c.drawCentredString(x, bottom - 20, str(k))
    c.setStrokeColor(black)
    c.setLineWidth(0.8)
    c.line(left, bottom, left + width, bottom)
    c.line(left, bottom, left, bottom + height)
    c.setFont("Times-Roman", 13)
    c.drawCentredString(left + width / 2, 12, "Pairs per training item, k")
    c.saveState()
    c.translate(17, bottom + height / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, "Mean test Spearman correlation")
    c.restoreState()
    for idx, m in enumerate(["Regression", "LinearSVM", "Hinge", "Bradley-Terry"]):
        color = HexColor(colors[m])
        c.setStrokeColor(color)
        c.setFillColor(color)
        c.setLineWidth(1.8)
        c.setDash(5, 3) if m == "Regression" else c.setDash()
        pts = [pos(k, curves[k][m]) for k in xs]
        p = c.beginPath()
        p.moveTo(*pts[0])
        for pt in pts[1:]:
            p.lineTo(*pt)
        c.drawPath(p)
        for x, y in pts:
            symbol(c, x, y, m)
        lx = 95 + (idx % 2) * 245
        ly = 344 - (idx // 2) * 22
        c.line(lx, ly, lx + 27, ly)
        symbol(c, lx + 13, ly, m)
        c.setDash()
        c.setFillColor(black)
        c.setFont("Times-Roman", 12)
        c.drawString(lx + 34, ly - 4, m.replace("Bradley-Terry", "Bradley-Terry"))
    c.showPage()
    c.save()
