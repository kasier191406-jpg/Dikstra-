import cv2
import numpy as np
import math
import heapq
from collections import deque

try:
    thinning = cv2.ximgproc.thinning
    def skeletonize(img_bin):
        return thinning(img_bin)
except Exception:
    from skimage.morphology import skeletonize as sk_skeletonize
    def skeletonize(img_bin):
        b = (img_bin // 255).astype(bool)
        sk = sk_skeletonize(b)
        return (sk.astype(np.uint8) * 255)

INF = 10**9


def preprocess_image(img):
    h, w = img.shape[:2]
    if max(h, w) > 1200:
        scale = 1200 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    th = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31, 8
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, 1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, 2)

    return img, closed


def neighbor_count(skel, y, x):
    cnt = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1]:
                if skel[ny, nx] > 0:
                    cnt += 1
    return cnt


def cluster_points(points, d=8):
    pts = list(points)
    out = []
    while pts:
        x, y = pts.pop(0)
        grp = [(x, y)]
        i = 0
        while i < len(pts):
            px, py = pts[i]
            if math.hypot(px - x, py - y) <= d:
                grp.append((px, py))
                pts.pop(i)
            else:
                i += 1
        mx = int(sum(p[0] for p in grp) / len(grp))
        my = int(sum(p[1] for p in grp) / len(grp))
        out.append((mx, my))
    return out


def detect_nodes(skel):
    raw = []
    for y in range(skel.shape[0]):
        for x in range(skel.shape[1]):
            if skel[y, x] == 0:
                continue
            c = neighbor_count(skel, y, x)
            if c == 1 or c >= 3:
                raw.append((x, y))
    return cluster_points(raw)


def build_graph(skel, nodes):
    sk = (skel > 0).astype(np.uint8)
    h, w = sk.shape

    coords = []
    for x, y in nodes:
        found = None
        for r in range(6):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and sk[ny, nx]:
                        found = (nx, ny)
                        break
                if found:
                    break
            if found:
                break
        coords.append(found if found else (x, y))

    n = len(coords)
    adj = [[INF] * n for _ in range(n)]
    for i in range(n):
        adj[i][i] = 0

    pix2node = {coords[i]: i for i in range(n)}

    for i, (sx, sy) in enumerate(coords):
        q = deque([(sy, sx)])
        vis = {(sy, sx)}
        parent = {(sy, sx): None}

        while q:
            y, x = q.popleft()

            if (x, y) in pix2node and pix2node[(x, y)] != i:
                j = pix2node[(x, y)]
                length = 0
                t = (y, x)
                while parent[t] is not None:
                    length += 1
                    t = parent[t]
                adj[i][j] = adj[j][i] = min(adj[i][j], length)

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and sk[ny, nx] and (ny, nx) not in vis:
                        vis.add((ny, nx))
                        parent[(ny, nx)] = (y, x)
                        q.append((ny, nx))

    return coords, adj


def dijkstra(adj, s):
    n = len(adj)
    dist = [INF] * n
    par = [-1] * n
    dist[s] = 0
    pq = [(0, s)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in range(n):
            if adj[u][v] < INF:
                nd = d + adj[u][v]
                if nd < dist[v]:
                    dist[v] = nd
                    par[v] = u
                    heapq.heappush(pq, (nd, v))
    return dist, par


def reconstruct(par, s, g):
    p = []
    cur = g
    while cur != -1:
        p.append(cur)
        if cur == s:
            break
        cur = par[cur]
    p.reverse()
    return p if p[0] == s else []


def draw(img, skel, coords, adj, path):
    out = img.copy()
    skc = cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)
    mask = skel > 0
    out[mask] = cv2.addWeighted(out, 0.6, skc, 0.4, 0)[mask]

    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if adj[i][j] < INF:
                cv2.line(out, coords[i], coords[j], (200, 200, 200), 1)

    for i, (x, y) in enumerate(coords):
        cv2.circle(out, (x, y), 6, (255, 255, 255), -1)
        cv2.circle(out, (x, y), 6, (0, 0, 0), 2)
        cv2.putText(out, str(i), (x + 7, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    for i in range(len(path) - 1):
        cv2.line(out, coords[path[i]], coords[path[i + 1]], (0, 0, 255), 3)

    cv2.imwrite("dijkstra_output.jpg", out)


def main(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Image not found")
        return

    orig, mask = preprocess_image(img)
    skel = skeletonize(mask)
    skel = (skel > 0).astype(np.uint8) * 255

    nodes = detect_nodes(skel)
    if len(nodes) < 2:
        print("Node detection failed")
        return

    coords, adj = build_graph(skel, nodes)

    for i, p in enumerate(coords):
        print(i, p)

    s = int(input("Start node: "))
    g = int(input("Goal node: "))

    dist, par = dijkstra(adj, s)
    path = reconstruct(par, s, g)

    if not path:
        print("No path")
        return

    print("Path:", path)
    print("Distance:", dist[g])

    draw(orig, skel, coords, adj, path)


if __name__ == "__main__":
    main("campus_map.jpg")