 ## Minitrabalho - "Seam Carving"

## 2) Representação dos Dados ---------------------------------------

# O problema foi tratado como um problema de caminho mínimo, em que cada pixel da imagem é um nó e a sua energia corresponde ao peso.
# O objetivo é encontrar um caminho vertical com o menor custo total de energia, para remover os pixels menos importantes da imagem.

### Energia dos Pixels
# A energia de cada pixel é calculada com base na diferença de cor com os seus vizinhos, tanto na horizontal como na vertical.
# São usadas as componentes R, G e B da imagem, aplicando uma fórmula baseada no gradiente, como indicado no enunciado.
# Este método identifica as zonas com mais detalhes visuais.

### Modelo de Grafo
# Apesar de não termos construído um grafo de forma explícita, representámos o problema como um grafo orientado e ponderado.
# Cada pixel liga-se aos três vizinhos da linha seguinte: à esquerda, ao centro e à direita.
# As ligações são sempre de cima para baixo e os pesos correspondem à energia dos pixels de destino.

### Representação Computacional
# A imagem é representada como um 'ndarray' do NumPy, e tanto a energia como os custos acumulados e os caminhos
# são guardados em matrizes. As ligações entre os nós são feitas usando índices, o que evita a necessidade de
# criar listas de adjacência ou representar o grafo com vértices e arestas.

### Vantagens
# Poupa memória, já que não usamos estruturas adicionais como dicionários ou objetos.
# Permite fazer os cálculos de forma rápida com arrays do NumPy.
# A abordagem é simples de implementar e adequada ao tipo de problema.

### Desvantagens
# Pode ser menos flexível se quisermos aplicar outros tipos de ligações entre pixels.
# Como não há um grafo construído de forma explícita, pode ser mais difícil perceber a estrutura do problema logo à partida.

## Não usámos a estrutura 'Graph' ou 'Digraph' fornecida nos materiais da UC, porque neste caso achámos que a representação matricial era suficiente para resolver o problema.


## 3.1) Estrutura de dados ---------------------------------------

# A classe SeamCarving utiliza principalmente arrays do tipo ndarray (NumPy).

# A imagem original é armazenada num array com dimensão (H, W, 3), onde H representa a altura, 
# W é a largura, e 3 são os canais de cor RGB.

# A função que calcula a energia cria um array 2D com os valores de energia de cada pixel, denominado 'energy' (H x W).

# Usamos arrays auxiliares 'cost' e 'backtrack' com as mesmas dimensões (H x W), 
# durante o cálculo da seam de menor energia.

# Estimativa de espaço:
# - Imagem: H x W x 3 valores
# - energy: H x W
# - cost e backtrack: H x W cada um
# No total, temos cerca de 6 x H x W valores.
# Considerando que cada valor ocupa 8 bytes (float64), o espaço total é aproximadamente 48 x H x W bytes.


from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

class SeamCarving:
    def __init__(self, image):
        self.image = image
    # 3.2.1 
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
    
    # 3.2.2
    # Tempo: O(H * W), onde H é a altura e W a largura da imagem.
    # A função percorre todos os pixels (exceto os das bordas) e realiza um número constante de operações para cada um.
    # Espaço: O(H * W), pois é criada uma matriz de energia com as mesmas dimensões da imagem original.


## 3.3
# 3.3.1
# Modelámos a imagem como um grafo em grelha onde cada pixel é um nó.
# Cada nó liga-se aos três vizinhos da linha seguinte (abaixo, abaixo à esquerda e abaixo à direita),
# com pesos iguais à energia do pixel de destino.
# Utilizámos uma abordagem de programação dinâmica para acumular os custos mínimos,
# evitando o uso de algoritmos genéricos como Dijkstra.

# 3.3.2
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
    
# 3.3.3
# A complexidade temporal do algoritmo é O(H ×W), onde H é a altura e W a largura da imagem,
# pois percorremos todos os pixels e avaliamos até três vizinhos por pixel.
# A complexidade espacial também é O(H × W), devido às matrizes de custo e backtrack.
# Em comparação com Dijkstra (O(E + V log V)), esta abordagem é mais eficiente
# no contexto da imagem em grelha.

# 3.3.4
# A nossa solução baseia-se em programação dinâmica, tal como proposto por Avidan e Shamir.
# Calculamos o custo mínimo acumulado linha a linha, com base nos três vizinhos da linha anterior,
# o que evita cálculos repetidos.
# Esta abordagem tem complexidade O(H × W) em tempo e espaço, sendo mais adequada e eficiente
# do que algoritmos de grafos genéricos.
# Fonte: Avidan, S., & Shamir, A. (2007). Seam Carving for Content-Aware Image Resizing.

# 3.4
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
    Vertical = 0
    Horizontal = 1

# 3.4.2
# Cálculo do caminho de menor custo (seam carving) tem uma complexidade de O(H × W) porque o algoritmo percorre toda
# a imagem uma linha de cada vez e, para cada pixel, calcula o custo mínimo acumulado a partir da linha anterior, 
# considerando três vizinhos (acima, à esquerda e à direita). Esta operação é feita de forma eficiente, evitando repetir cálculos.

# 4
def resize_image(image, percentage, direction : Direction):
    seam_carving = SeamCarving(image)
    remove = percentage / 100
    if direction == Direction.Vertical:
        H, W, C = image.shape
        #quantos pixeis sao removidos
        image_remove = int(W * remove)
        for _ in range(image_remove):
            path = seam_carving.find_vertical_seam()
            seam_carving.remove_vertical_seam(path)
        return seam_carving.picture()
    elif direction == Direction.Horizontal:
        rotated_image = np.rot90(image , k=-1)
        final_image = resize_image(rotated_image, percentage, Direction.Vertical)
        return np.rot90( final_image, k=1)
    
# Função para carregar a imagem
def load_image(image_path):
    image = Image.open(image_path)
    return np.array(image)

# Testar
image = load_image('test_small.png')
plt.imshow(image)
plt.axis('off')
plt.show()
seam_carving = SeamCarving(image)
energy_map = seam_carving._calculate_energy()
plt.imshow(energy_map, cmap='gray')
plt.axis('off')
plt.title("Energy Map")
plt.show()
print("Energy Map:")
print(energy_map)
path = seam_carving.find_vertical_seam()
print("Path:", path)
seam_carving.remove_vertical_seam(path)
plt.imshow(image)
plt.axis('off')
plt.title("New Image")
plt.show()

image = load_image('img-broadway_tower.jpg')
plt.imshow(image)
plt.axis('off')
plt.show()
image = resize_image(image, 50, Direction.Vertical)
plt.imshow(image)
plt.axis('off')
plt.show()

## 5.2) Visualizamos alguns tutoriais de phyton no youtube para fazer o projeto, para além do material da UC.

