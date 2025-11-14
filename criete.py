# Базовая модель
model = Autoencoder()
model.build_model()
model.compile_model()

# Или улучшенная модель
model = ImprovedAutoencoder()
model.build_improved_model()
model.compile_model()

# Или через фабрику
model = create_autoencoder("improved", latent_dim=256)
model.build_model()