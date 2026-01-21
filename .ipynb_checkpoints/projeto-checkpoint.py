from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

class SeamCarving:
    def __init__(self, image):
        self.image = image
    
    def _calculate_energy(self):
        H, W, _= self.image.shape
        energy = np.zeros((H, W))
        for y in range(1, H - 1):
            for x in range(1, W - 1):
                rx = int(self.image[y, x + 1, 0]) - int(self.image[y, x - 1, 0])
                gx = int(self.image[y, x + 1, 1]) - int(self.image[y, x - 1, 1])
                bx = int(self.image[y, x + 1, 2]) - int(self.image[y, x - 1, 2])
                dx = rx**2 + gx**2 + bx**2
                ry = int(self.image[y + 1, x, 0]) - int(self.image[y - 1, x, 0])
                gy = int(self.image[y + 1, x, 1]) - int(self.image[y - 1, x, 1])
                by = int(self.image[y + 1, x, 2]) - int(self.image[y - 1, x, 2])
                dy = ry**2 + gy**2 + by**2
                energy[y, x] = np.sqrt(dx + dy)
        energy[0, :] = 1e10
        energy[-1, :] = 1e10
        energy[:, 0] = 1e10
        energy[:, -1] = 1e10
        return energy
    

    def find_vertical_seam(self):
        energy = self._calculate_energy()
        H, W = energy.shape
        cost = np.zeros_like(energy)
        backtrack = np.zeros_like(energy, dtype=int)
        
        # Inicializar a primeira linha do custo
        cost[0] = energy[0]
        
        # Preencher a matriz de custos acumulados
        for y in range(1, H):
            for x in range(W):
                # Verificar limites esquerda/direita
                min_x = max(0, x-1)
                max_x = min(W-1, x+1)
                
                # Encontrar mínimo na linha anterior
                min_val = cost[y-1, min_x]
                min_pos = min_x
                
                for xp in range(min_x, max_x+1):
                    if cost[y-1, xp] < min_val:
                        min_val = cost[y-1, xp]
                        min_pos = xp
                
                cost[y, x] = energy[y, x] + min_val
                backtrack[y, x] = min_pos
        
        # Encontrar a seam de menor custo
        seam = []
        min_x = np.argmin(cost[-1])
        seam.append((H-1, min_x))
        
        # Traçar o caminho de volta
        for y in range(H-1, 0, -1):
            min_x = backtrack[y, min_x]
            seam.append((y-1, min_x))
        
        seam.reverse()
        return seam
       

    def remove_vertical_seam(self, seam):
        H, W, C= self.image.shape
        new_image = np.zeros((H, W - 1, C), dtype=self.image.dtype)
        for y in range(H):  # Itera por todas as linhas da imagem
          x = seam[y][1]  # Pega a posição x da seam para a linha y
        
        # Copia a parte da esquerda da imagem antes da seam
          new_image[y, :x, :] = self.image[y, :x, :]
        # Copia a parte da direita da imagem depois da seam e desloca para a esquerda
          new_image[y, x:, :] = self.image[y, x + 1:, :]
        self.image = new_image
        return self.image

    def picture(self):
        return self.image

class Direction:
    Vertical = 1
    Horizontal = 1

def resize_image(image, percentage, direction : Direction):
    seam_carving = SeamCarving(image)
    remove = percentage / 100
    if direction == Direction.Vertical:
        H, W, C = image.shape
        #quantos pixeis sao removidos
        image_remove = int(W * remove)
        for _ in range(image_remove):
            path = seam_carving.find_vertical_seam()
            new_image = seam_carving.remove_vertical_seam(path)
        return new_image
    # elif direction == Direction.Horizontal:
    #     image = np.rot90(image , k=-1)
    #     H, W, C = image.shape
    #     new_image = np.zeros((H * (1 - remove), W, C))
    
# Função para carregar a imagem
def load_image(image_path):
    image = Image.open(image_path)
    return np.array(image)

# Testar
image = load_image('test_small.png')
# plt.imshow(image)
# plt.axis('off')
# plt.show()
seam_carving = SeamCarving(image)
energy_map = seam_carving._calculate_energy()
# plt.imshow(energy_map, cmap='gray')
# plt.axis('off')
# plt.title("Energy Map")
# plt.show()
print("Energy Map:")
print(energy_map)
# path = seam_carving.find_vertical_seam()
# print("Path:", path)
# seam_carving.remove_vertical_seam(path)
# plt.imshow(image)
# plt.axis('off')
# plt.title("New Image")
# plt.show()

image = load_image('img-broadway_tower.jpg')
plt.imshow(image)
plt.axis('off')
plt.show()
image = resize_image(image, 50, Direction.Vertical)
plt.imshow(image)
plt.axis('off')
plt.show()

