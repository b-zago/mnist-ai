# train.py
print(">>> Start training script")

from utilities import load_mnist_images, load_mnist_labels
from model import NeuralNetwork
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    X_train = load_mnist_images('../Dataset/train-images.idx3-ubyte')
    y_train = load_mnist_labels('../Dataset/train-labels.idx1-ubyte')
    X_test = load_mnist_images('../Dataset/t10k-images.idx3-ubyte')
    y_test = load_mnist_labels('../Dataset/t10k-labels.idx1-ubyte')

    nn = NeuralNetwork(input_size=784, hidden_size=128, output_size=10, lr=0.1)

    epochs = 10
    batch_size = 100

    for epoch in range(epochs):
        permutation = np.random.permutation(X_train.shape[0])
        X_train, y_train = X_train[permutation], y_train[permutation]

        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            y_pred = nn.forward(X_batch)
            nn.backward(X_batch, y_batch)

        train_pred = np.argmax(nn.forward(X_train[:1000]), axis=1)
        acc = np.mean(train_pred == y_train[:1000])
        print(f"Epoch {epoch+1}/{epochs} - Accuracy: {acc:.4f}")

    # Rysowanie interaktywne
    print("\nNarysuj cyfrę na ekranie (zamknij okno, aby zakończyć)")
    
    drawing = np.zeros((28, 28))  # Czarne tło
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Narysuj cyfrę (lewy przycisk myszy), zamknij okno aby przewidzieć")
    img_plot = ax.imshow(drawing, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')
    
    def on_draw(event):
        if event.inaxes and event.button == 1:
            x, y = int(event.xdata), int(event.ydata)
            # Rysuj z gradientem (anti-aliasing) - cieńsza linia
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 28 and 0 <= ny < 28:
                        dist = np.sqrt(dx**2 + dy**2)
                        intensity = max(0, 1 - dist / 1.5)
                        drawing[ny, nx] = min(1, drawing[ny, nx] + intensity * 0.6)
            img_plot.set_data(drawing)
            fig.canvas.draw()
    
    fig.canvas.mpl_connect('button_press_event', on_draw)
    fig.canvas.mpl_connect('motion_notify_event', on_draw)
    plt.show()
    
    # Predykcja po zamknięciu okna
    if np.sum(drawing) > 0:  # Sprawdź czy coś narysowano
        # Preprocessing jak w MNIST
        from scipy.ndimage import center_of_mass, shift
        
        # 1. Znajdź środek masy i przesuń do centrum
        cy, cx = center_of_mass(drawing)
        shift_y, shift_x = 14 - cy, 14 - cx
        drawing_centered = shift(drawing, (shift_y, shift_x), mode='constant')
        
        # 2. Wygładzenie Gaussa (opcjonalne, odkomentuj jeśli potrzebne)
        # from scipy.ndimage import gaussian_filter
        # drawing_centered = gaussian_filter(drawing_centered, sigma=0.5)
        
        # Pokaż co trafia do sieci
        fig2, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
        ax1.imshow(drawing, cmap='gray')
        ax1.set_title("Oryginalny rysunek")
        ax1.axis('off')
        
        ax2.imshow(drawing_centered, cmap='gray')
        ax2.set_title("Po centrowaniu")
        ax2.axis('off')
        
        # Dla porównania pokaż przykład z MNIST
        ax3.imshow(X_test[0].reshape(28, 28), cmap='gray')
        ax3.set_title(f"Przykład z MNIST (cyfra {y_test[0]})")
        ax3.axis('off')
        plt.show()
        
        pred = np.argmax(nn.forward(drawing_centered.reshape(1, 784)), axis=1)[0]
        print(f"\nPredykcja: {pred}")
        print(f"Min: {drawing_centered.min()}, Max: {drawing_centered.max()}, Mean: {drawing_centered.mean():.3f}")