import pyxel
import math
import random
import time

# --- 設定項目 (Settings) ---
# NOTE: 640x400は非常に時間がかかります。まずは小さい解像度で試すことをお勧めします。
# The 640x400 resolution is very slow. It is recommended to try a smaller resolution first.
WIDTH, HEIGHT = 320, 200
# WIDTH, HEIGHT = 640, 400  # 高解像度（描画に非常に時間がかかります）

SAMPLES_PER_PIXEL = 8  # 1ピクセルあたりのサンプル数（アンチエイリアシング用）(Samples per pixel for anti-aliasing)
MAX_DEPTH = 8  # レイの再帰追跡の最大深度 (Max recursion depth for rays)


# --- 3次元ベクトルクラス (3D Vector Class) ---
class Vec3:
    """3次元ベクトルを扱うクラス"""

    def __init__(self, x=0, y=0, z=0):
        self.x, self.y, self.z = x, y, z

    def __repr__(self):
        return f"Vec3({self.x}, {self.y}, {self.z})"

    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def multiply(self, other):
        """要素ごとの乗算 (Element-wise multiplication)"""
        return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)

    def __truediv__(self, scalar):
        return self * (1 / scalar)

    def dot(self, other):
        """ドット積 (Dot product)"""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other):
        """クロス積 (Cross product)"""
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length_squared(self):
        return self.dot(self)

    def length(self):
        return math.sqrt(self.length_squared())

    def normalize(self):
        l = self.length()
        return self if l == 0 else self / l


# --- レイ(光線)クラス (Ray Class) ---
class Ray:
    """レイ（光線）を扱うクラス"""

    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction.normalize()


# --- 材質クラス (Material Class) ---
class Material:
    """物体の材質を定義するクラス"""

    def __init__(self, color, type="diffuse", reflectivity=0.0, ior=1.0, fuzz=0.0):
        self.color = color
        self.type = type  # 'diffuse', 'reflective', 'refractive'
        self.reflectivity = reflectivity  # 反射率
        self.ior = ior  # 屈折率 (Index of Refraction)
        self.fuzz = fuzz  # 金属のぼかし具合 (Fuzziness for metals)


# --- 交差情報 (Hit Information) ---
class HitInfo:
    def __init__(self, t, point, normal, obj):
        self.t = t
        self.point = point
        self.normal = normal
        self.obj = obj
        self.material = obj.material


# --- オブジェクトの基底クラス (Hitable Base Class) ---
class Hitable:
    """シーン内のオブジェクトの基底クラス"""

    def __init__(self, material):
        self.material = material

    def intersect(self, ray):
        raise NotImplementedError


# --- 球体クラス (Sphere Class) ---
class Sphere(Hitable):
    """球体オブジェクト"""

    def __init__(self, center, radius, material):
        super().__init__(material)
        self.center = center
        self.radius = radius

    def intersect(self, ray):
        oc = ray.origin - self.center
        a = ray.direction.dot(ray.direction)
        b = 2.0 * oc.dot(ray.direction)
        c = oc.dot(oc) - self.radius**2
        discriminant = b**2 - 4 * a * c
        if discriminant < 0:
            return None

        sqrt_d = math.sqrt(discriminant)
        t = (-b - sqrt_d) / (2.0 * a)
        if t < 1e-4:
            t = (-b + sqrt_d) / (2.0 * a)
            if t < 1e-4:
                return None

        point = ray.origin + ray.direction * t
        normal = (point - self.center).normalize()
        return HitInfo(t, point, normal, self)


# --- 平面クラス (Plane Class) ---
class Plane(Hitable):
    """平面オブジェクト（床）"""

    def __init__(self, point, normal, material):
        super().__init__(material)
        self.point = point
        self.normal = normal.normalize()

    def intersect(self, ray):
        denom = self.normal.dot(ray.direction)
        if abs(denom) > 1e-6:
            t = (self.point - ray.origin).dot(self.normal) / denom
            if t >= 1e-4:
                hit_point = ray.origin + ray.direction * t

                # チェッカーボードパターンのための動的なマテリアル生成
                c = self.material.color
                if (math.floor(hit_point.x * 2) + math.floor(hit_point.z * 2)) % 2 == 0:
                    c = Vec3(0.9, 0.9, 0.9)
                else:
                    c = Vec3(0.1, 0.1, 0.1)

                dyn_material = Material(c, type="diffuse", reflectivity=0.2)

                hit_info = HitInfo(t, hit_point, self.normal, self)
                hit_info.material = dyn_material
                return hit_info
        return None


# --- レイトレーシングアプリケーション (Raytracing Application) ---
class App:
    def __init__(self):
        pyxel.init(WIDTH, HEIGHT, title="Pyxel Raytracer", fps=60)
        pyxel.mouse(False)
        # ★修正: bltで黒(色番号0)が透明色として扱われるため、背景クリアを黒以外にする
        # MODIFIED: Set background color to non-black because black (color 0) is transparent for blt
        pyxel.cls(1)

        # レンダリング状態の初期化
        self.status = "Rendering..."
        self.rendering_complete = False
        self.current_y = 0
        self.start_time = time.time()

        # カメラ設定 (Camera Setup)
        self.camera_pos = Vec3(0, 0.9, -2.2)
        self.look_at = Vec3(0, 0.4, 0)
        self.view_up = Vec3(0, 1, 0)

        # シーン設定 (Scene Setup)
        self.lights = [
            {"position": Vec3(-20, 20, -20), "color": Vec3(1, 1, 1), "intensity": 1.0},
            {"position": Vec3(20, 10, 0), "color": Vec3(1, 1, 1), "intensity": 0.5},
        ]
        self.ambient_light = 0.1

        self.scene = [
            Sphere(
                Vec3(-1.2, 0.5, 0), 0.5, Material(Vec3(0.5, 0.2, 0.7), type="diffuse")
            ),
            Sphere(
                Vec3(0, 0.5, 0),
                0.5,
                Material(
                    Vec3(0.8, 0.8, 0.9), type="reflective", reflectivity=0.9, fuzz=0.05
                ),
            ),
            Sphere(
                Vec3(1.2, 0.5, 0),
                0.5,
                Material(Vec3(1, 1, 1), type="refractive", ior=1.5),
            ),
            Plane(Vec3(0, 0, 0), Vec3(0, 1, 0), Material(Vec3(), type="diffuse")),
        ]

        # Pyxelの16色パレット
        self.pyxel_palette_rgb = [
            (0, 0, 0),
            (29, 43, 83),
            (126, 37, 83),
            (0, 135, 81),
            (171, 82, 54),
            (95, 87, 79),
            (194, 195, 199),
            (255, 241, 232),
            (255, 0, 77),
            (255, 163, 0),
            (255, 236, 39),
            (0, 228, 54),
            (41, 173, 255),
            (131, 118, 156),
            (255, 119, 168),
            (255, 204, 170),
        ]
        self.pyxel_palette_vec3 = [
            Vec3(r / 255, g / 255, b / 255) for r, g, b in self.pyxel_palette_rgb
        ]

        # バッファとカメラのセットアップ
        self.frame_buffer = [
            [Vec3(0, 0, 0) for _ in range(HEIGHT)] for _ in range(WIDTH)
        ]
        self.dither_errors = [
            [Vec3(0, 0, 0) for _ in range(HEIGHT)] for _ in range(WIDTH)
        ]
        self.setup_camera()

        pyxel.run(self.update, self.draw)

    def setup_camera(self):
        """カメラのビューポート関連の変数を計算して保持"""
        aspect_ratio = WIDTH / HEIGHT
        focal_length = 1.8

        w = (self.camera_pos - self.look_at).normalize()
        u = self.view_up.cross(w).normalize()
        v = w.cross(u)

        viewport_height = 2.0
        viewport_width = aspect_ratio * viewport_height

        self.horizontal = u * viewport_width
        self.vertical = v * viewport_height
        self.lower_left_corner = (
            self.camera_pos - self.horizontal / 2 - self.vertical / 2 - w * focal_length
        )

    def find_closest_palette_color(self, color):
        """最も近いPyxelパレットの色を探す"""
        min_dist_sq = float("inf")
        closest_index = 0
        for i, p_color in enumerate(self.pyxel_palette_vec3):
            dist_sq = (color - p_color).length_squared()
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                closest_index = i
        return closest_index

    def trace(self, ray):
        """レイとオブジェクトの交差判定"""
        closest_hit = None
        min_t = float("inf")
        for obj in self.scene:
            hit_info = obj.intersect(ray)
            if hit_info and hit_info.t < min_t:
                min_t = hit_info.t
                closest_hit = hit_info
        return closest_hit

    def ray_color(self, ray, depth):
        """レイの色を計算"""
        if depth >= MAX_DEPTH:
            return Vec3(0, 0, 0)

        hit = self.trace(ray)

        if not hit:
            return Vec3(0.5, 0.7, 1.0)  # 空の色 (Sky color)

        mat = hit.material

        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        # ★ 修正: 屈折マテリアルの計算ロジックを全面的に修正
        # ★ MODIFIED: Completely overhaul the calculation logic for refractive materials
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        if mat.type == "refractive":
            # 光線が媒質に入るか出るかで、法線と屈折率の比を調整
            outward_normal = hit.normal
            refraction_ratio = 1.0 / mat.ior
            if ray.direction.dot(hit.normal) > 0:  # 光線が内側から外側へ
                outward_normal = -1 * hit.normal
                refraction_ratio = mat.ior

            cos_theta = min(-ray.direction.dot(outward_normal), 1.0)
            sin_theta = math.sqrt(1.0 - cos_theta**2)

            # 全内部反射のチェック
            cannot_refract = refraction_ratio * sin_theta > 1.0

            # シュリックの近似式を用いて反射率を計算
            r0 = ((1 - refraction_ratio) / (1 + refraction_ratio)) ** 2
            reflectance = r0 + (1 - r0) * ((1 - cos_theta) ** 5)

            # 全内部反射が起きるか、反射率に基づいて反射を決定
            if cannot_refract or reflectance > random.random():
                # 反射
                reflection_dir = (
                    ray.direction - 2 * ray.direction.dot(hit.normal) * hit.normal
                )
                scattered_ray = Ray(hit.point + hit.normal * 1e-4, reflection_dir)
            else:
                # 屈折
                refract_dir_perp = refraction_ratio * (
                    ray.direction + cos_theta * outward_normal
                )
                refract_dir_para = (
                    -math.sqrt(abs(1.0 - refract_dir_perp.length_squared()))
                    * outward_normal
                )
                refract_dir = refract_dir_perp + refract_dir_para
                scattered_ray = Ray(hit.point - outward_normal * 1e-4, refract_dir)

            # 再帰的に色を計算
            return self.ray_color(scattered_ray, depth + 1)

        # --- 以下は diffuse と reflective マテリアルの計算 ---

        diffuse_color = Vec3(0, 0, 0)
        for light in self.lights:
            light_dir = (light["position"] - hit.point).normalize()

            # 影の計算
            shadow_ray = Ray(hit.point + hit.normal * 1e-4, light_dir)
            shadow_hit = self.trace(shadow_ray)
            # 影になっているかどうかの判定（光源までの間に遮蔽物があるか）
            in_shadow = (
                shadow_hit is not None
                and shadow_hit.t < (light["position"] - hit.point).length()
            )

            if not in_shadow:
                diffuse_intensity = max(0, hit.normal.dot(light_dir))
                diffuse_color += (
                    mat.color.multiply(light["color"])
                    * diffuse_intensity
                    * light["intensity"]
                )

        reflected_color = Vec3(0, 0, 0)
        if mat.type == "reflective" or mat.reflectivity > 0:
            reflection_dir = (
                ray.direction - 2 * ray.direction.dot(hit.normal) * hit.normal
            )
            # 金属のぼかし表現
            if mat.fuzz > 0:
                reflection_dir += (
                    Vec3(
                        random.uniform(-1, 1),
                        random.uniform(-1, 1),
                        random.uniform(-1, 1),
                    ).normalize()
                    * mat.fuzz
                )

            reflected_ray = Ray(hit.point + hit.normal * 1e-4, reflection_dir)
            reflected_color = self.ray_color(reflected_ray, depth + 1)

        # 最終的な色の合成
        final_color = (diffuse_color + self.ambient_light * mat.color) * (
            1 - mat.reflectivity
        ) + reflected_color * mat.reflectivity
        return final_color

    def update(self):
        """1フレームに1行ずつレンダリングとディザリングを行う"""
        if self.rendering_complete:
            return

        y = self.current_y
        self.status = f"Rendering... {y+1}/{HEIGHT}"

        # 1行分のレンダリング
        for x in range(WIDTH):
            pixel_color = Vec3(0, 0, 0)
            for _ in range(SAMPLES_PER_PIXEL):
                px = (x + random.random()) / (WIDTH - 1)
                py = (HEIGHT - 1 - y + random.random()) / (HEIGHT - 1)
                ray_dir = (
                    self.lower_left_corner
                    + self.horizontal * px
                    + self.vertical * py
                    - self.camera_pos
                )
                ray = Ray(self.camera_pos, ray_dir)
                pixel_color += self.ray_color(ray, 0)
            self.frame_buffer[x][y] = pixel_color / SAMPLES_PER_PIXEL

        # 1行分のディザリング (Floyd-Steinberg)
        for x in range(WIDTH):
            original_color = self.frame_buffer[x][y] + self.dither_errors[x][y]
            # 色を[0, 1]の範囲にクランプ
            original_color.x = max(0, min(1, original_color.x))
            original_color.y = max(0, min(1, original_color.y))
            original_color.z = max(0, min(1, original_color.z))

            palette_index = self.find_closest_palette_color(original_color)
            palette_color_vec = self.pyxel_palette_vec3[palette_index]

            pyxel.image(0).pset(x, y, palette_index)

            # 誤差拡散
            quant_error = original_color - palette_color_vec

            if x + 1 < WIDTH:
                self.dither_errors[x + 1][y] += quant_error * (7 / 16)
            if x - 1 >= 0 and y + 1 < HEIGHT:
                self.dither_errors[x - 1][y + 1] += quant_error * (3 / 16)
            if y + 1 < HEIGHT:
                self.dither_errors[x][y + 1] += quant_error * (5 / 16)
            if x + 1 < WIDTH and y + 1 < HEIGHT:
                self.dither_errors[x + 1][y + 1] += quant_error * (1 / 16)

        self.current_y += 1
        if self.current_y >= HEIGHT:
            self.rendering_complete = True
            total_time = time.time() - self.start_time
            self.status = f"Done! (Total time: {total_time:.2f}s)"

    def draw(self):
        """メインループの描画処理"""
        # レンダリング中は背景を描画しないことで、途中経過が見えるようにする
        if not self.rendering_complete:
            pyxel.cls(1)  # 濃い青色でクリア

        # imageバンク0にレンダリングされた画像を画面に転送
        # 色0は透明色として扱われる
        pyxel.blt(0, 0, 0, 0, 0, WIDTH, HEIGHT, 0)
        pyxel.text(5, 5, self.status, 7)


if __name__ == "__main__":
    App()
