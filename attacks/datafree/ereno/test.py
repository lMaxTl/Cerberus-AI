import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os 

from dataset import ERENODatasetGAN 

# --- Gerätekonfiguration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Datensatz laden und Metadaten extrahieren ---
DATA_PATH = "D:\Programmier Projekte\Master\Model-Stealing-Detection\data\ereno" 
# Stelle sicher, dass die ARFF-Dateien hier existieren (z.B. train.arff, test.arff)
if not os.path.exists(DATA_PATH) or not os.path.exists(os.path.join(DATA_PATH, 'train.arff')):
    print(f"ERROR: Data path '{DATA_PATH}' or 'train.arff' not found. Please check the path.")
    exit()

ereno_gan_ds = ERENODatasetGAN(data_path=DATA_PATH, val_split_ratio=0.1) # 10% für Validierung

# Metadaten aus dem Dataset-Objekt holen
N_NUMERICAL_FEATURES = ereno_gan_ds.num_numerical_features
N_CATEGORICAL_FEATURES_ORIGINAL = ereno_gan_ds.num_categorical_features_original
CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES = ereno_gan_ds.categorical_feature_original_cardinalities_list
CLASS_CARDINALITY = ereno_gan_ds.num_classes

if None in [N_NUMERICAL_FEATURES, N_CATEGORICAL_FEATURES_ORIGINAL, CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES, CLASS_CARDINALITY]:
    print("ERROR: Metadaten konnten nicht vollständig aus dem Dataset geladen werden. Überprüfe die ERENODatasetGAN-Klasse.")
    exit()
if not CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES and N_CATEGORICAL_FEATURES_ORIGINAL > 0:
    print("ERROR: CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES ist leer, obwohl kategoriale Features erwartet werden.")
    exit()


print(f"Numerische Features: {N_NUMERICAL_FEATURES}")
print(f"Kategoriale Features (Original): {N_CATEGORICAL_FEATURES_ORIGINAL}")
print(f"Kardinalitäten der kat. Features: {CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES}")
print(f"Anzahl Klassen: {CLASS_CARDINALITY}")

N_EFFECTIVE_FEATURE_TOKENS = N_NUMERICAL_FEATURES + N_CATEGORICAL_FEATURES_ORIGINAL


# --- Hyperparameter und Konfigurationen ---
LATENT_DIM = 128
EMBEDDING_DIM_CAT = 32 # Embedding-Größe für jedes der 11 ursprünglichen kat. Features
EMBEDDING_DIM_CLASS = 16 # Embedding-Größe für das Klassenlabel
TRANSFORMER_NHEAD = 4
TRANSFORMER_N_ENCODER_LAYERS = 3 # Für Encoder und Discriminator Body
TRANSFORMER_N_DECODER_LAYERS = 3 # Für Generator Body
TRANSFORMER_DIM_FEEDFORWARD = 256
DROPOUT = 0.1

LR_G = 0.0002
LR_D = 0.0002
LR_VAE = 0.0001 # Für Encoder und VAE-Teil des Generators
BETA1 = 0.5
EPOCHS = 100 # TODO: Für echtes Training erhöhen
BATCH_SIZE = 64

W_RECON = 1.0
W_KL = 0.5
W_ADV = 0.1 # Gewicht für adversariellen Verlust des Generators
W_CONSTRAINT = 0.05 # Gewicht für Constraint-Verlust

# --- DataLoaders ---
train_loader, val_loader, test_loader = ereno_gan_ds.get_data_loaders(batch_size=BATCH_SIZE)
if val_loader is None:
    print("Kein Validation-Loader erstellt, da val_split_ratio <= 0 oder zu klein.")


# --- Transformer Module (Bausteine) ---
class TabularTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, num_layers, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        return self.transformer_encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask)



# --- VAE-Komponenten ---
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, EMBEDDING_DIM_CAT) for cardinality in CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES
        ])
        self.class_embedding = nn.Embedding(CLASS_CARDINALITY, EMBEDDING_DIM_CLASS)
        
        self.num_feature_projection = nn.Linear(1, EMBEDDING_DIM_CAT)
        self.class_projection_to_feature_dim = nn.Linear(EMBEDDING_DIM_CLASS, EMBEDDING_DIM_CAT)

        self.transformer_encoder = TabularTransformerEncoder(
            d_model=EMBEDDING_DIM_CAT, nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD, num_layers=TRANSFORMER_N_ENCODER_LAYERS, dropout=DROPOUT
        )
        
        self.fc_mean = nn.Linear((N_EFFECTIVE_FEATURE_TOKENS + 1) * EMBEDDING_DIM_CAT, LATENT_DIM)
        self.fc_logvar = nn.Linear((N_EFFECTIVE_FEATURE_TOKENS + 1) * EMBEDDING_DIM_CAT, LATENT_DIM)

    def forward(self, x_num, x_cat_indices, c_indices):
        embedded_nums = self.num_feature_projection(x_num.unsqueeze(-1))
        
        embedded_cats_list = []
        if N_CATEGORICAL_FEATURES_ORIGINAL > 0:
            for i, embed_layer in enumerate(self.cat_embeddings):
                embedded_cats_list.append(embed_layer(x_cat_indices[:, i]).unsqueeze(1))
            embedded_cats = torch.cat(embedded_cats_list, dim=1)
            all_feature_embeddings = torch.cat([embedded_nums, embedded_cats], dim=1)
        else:
            all_feature_embeddings = embedded_nums

        embedded_class = self.class_embedding(c_indices.squeeze(-1))
        projected_class_emb = self.class_projection_to_feature_dim(embedded_class).unsqueeze(1)
        transformer_input = torch.cat([all_feature_embeddings, projected_class_emb], dim=1)
        
        transformer_output = self.transformer_encoder(transformer_input)
        h = transformer_output.reshape(transformer_output.size(0), -1)
        return self.fc_mean(h), self.fc_logvar(h)

# --- Generator (CT-VAE-G) ---
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding = nn.Embedding(CLASS_CARDINALITY, EMBEDDING_DIM_CLASS)
        self.input_projection_to_sequence = nn.Linear(LATENT_DIM + EMBEDDING_DIM_CLASS, N_EFFECTIVE_FEATURE_TOKENS * EMBEDDING_DIM_CAT)

        self.transformer_generator_body = TabularTransformerEncoder(
            d_model=EMBEDDING_DIM_CAT, nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD, num_layers=TRANSFORMER_N_DECODER_LAYERS, dropout=DROPOUT
        )
        self.out_numerical_head = nn.Linear(EMBEDDING_DIM_CAT, 1)
        self.out_categorical_heads = nn.ModuleList([
            nn.Linear(EMBEDDING_DIM_CAT, cardinality) for cardinality in CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES
        ])
        self.sigmoid_out = nn.Sigmoid()

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std).to(std.device) 
        return mean + eps * std

    def forward(self, z_noise_or_vae_sample, c_indices, use_vae_sampling=True, vae_mean=None, vae_logvar=None):
        if use_vae_sampling and vae_mean is not None and vae_logvar is not None:
            sampled_latent = self.reparameterize(vae_mean, vae_logvar)
        else:
            sampled_latent = z_noise_or_vae_sample

        embedded_class = self.class_embedding(c_indices.squeeze(-1))
        gen_input_combined = torch.cat([sampled_latent, embedded_class], dim=1)
        
        h_sequence = self.input_projection_to_sequence(gen_input_combined)
        h_sequence = h_sequence.view(h_sequence.size(0), N_EFFECTIVE_FEATURE_TOKENS, EMBEDDING_DIM_CAT)
        transformer_output_sequence = self.transformer_generator_body(h_sequence)

        numerical_tokens_out = transformer_output_sequence[:, :N_NUMERICAL_FEATURES, :]
        generated_numerical = self.sigmoid_out(self.out_numerical_head(numerical_tokens_out)).squeeze(-1)

        generated_categorical_logits_list = []
        if N_CATEGORICAL_FEATURES_ORIGINAL > 0:
            categorical_tokens_out = transformer_output_sequence[:, N_NUMERICAL_FEATURES:, :]
            for i in range(N_CATEGORICAL_FEATURES_ORIGINAL):
                logits = self.out_categorical_heads[i](categorical_tokens_out[:, i, :])
                generated_categorical_logits_list.append(logits)
        
        return generated_numerical, generated_categorical_logits_list

# --- Diskriminator (CT-D) ---
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, EMBEDDING_DIM_CAT) for cardinality in CATEGORICAL_FEATURE_ORIGINAL_CARDINALITIES
        ])
        self.class_embedding = nn.Embedding(CLASS_CARDINALITY, EMBEDDING_DIM_CLASS)
        self.num_feature_projection = nn.Linear(1, EMBEDDING_DIM_CAT)
        self.class_projection_to_feature_dim = nn.Linear(EMBEDDING_DIM_CLASS, EMBEDDING_DIM_CAT)

        self.transformer_discriminator_body = TabularTransformerEncoder(
            d_model=EMBEDDING_DIM_CAT, nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD, num_layers=TRANSFORMER_N_ENCODER_LAYERS, dropout=DROPOUT
        )
        self.fc_out = nn.Linear((N_EFFECTIVE_FEATURE_TOKENS + 1) * EMBEDDING_DIM_CAT, 1)

    def forward(self, x_num, x_cat_input, c_indices, is_data_from_generator=False):
        embedded_nums = self.num_feature_projection(x_num.unsqueeze(-1))
        
        embedded_cats_list = []
        if N_CATEGORICAL_FEATURES_ORIGINAL > 0:
            if is_data_from_generator:
                for i, (logits, embed_layer) in enumerate(zip(x_cat_input, self.cat_embeddings)):
                    probs = F.softmax(logits, dim=-1)
                    weighted_embedding = (probs @ embed_layer.weight).unsqueeze(1)
                    embedded_cats_list.append(weighted_embedding)
            else: 
                for i, embed_layer in enumerate(self.cat_embeddings):
                    embedded_cats_list.append(embed_layer(x_cat_input[:, i]).unsqueeze(1))
            embedded_cats = torch.cat(embedded_cats_list, dim=1)
            all_feature_embeddings = torch.cat([embedded_nums, embedded_cats], dim=1)
        else:
            all_feature_embeddings = embedded_nums
            
        embedded_class = self.class_embedding(c_indices.squeeze(-1))
        projected_class_emb = self.class_projection_to_feature_dim(embedded_class).unsqueeze(1)
        transformer_input = torch.cat([all_feature_embeddings, projected_class_emb], dim=1)
        
        transformer_output = self.transformer_discriminator_body(transformer_input)
        h = transformer_output.reshape(transformer_output.size(0), -1)
        return self.fc_out(h)


# --- Modelle initialisieren und auf Device verschieben ---
encoder = Encoder().to(device)
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# --- Verlustfunktionen ---
adversarial_loss_fn = nn.BCEWithLogitsLoss()
reconstruction_loss_numerical_fn = nn.MSELoss(reduction='sum')
reconstruction_loss_categorical_fn = nn.CrossEntropyLoss(reduction='sum')

def vae_loss_function(gen_num, gen_cat_logits_list, real_num, real_cat_indices, mean, logvar):
    loss_recon_num = reconstruction_loss_numerical_fn(gen_num, real_num)
    loss_recon_cat = torch.tensor(0.0, device=gen_num.device)
    if N_CATEGORICAL_FEATURES_ORIGINAL > 0:
        for i in range(len(gen_cat_logits_list)):
            loss_recon_cat += reconstruction_loss_categorical_fn(gen_cat_logits_list[i], real_cat_indices[:, i])
    
    total_recon_loss = (loss_recon_num + loss_recon_cat) / real_num.size(0)
    kl_div = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp()) / real_num.size(0)
    return total_recon_loss, kl_div

def constraint_satisfaction_loss(generated_numerical, generated_categorical_logits_list, class_label_indices):
    # generated_numerical: (batch_size, N_NUMERICAL_FEATURES)
    # generated_categorical_logits_list: Liste von (batch_size, cardinality_i)
    # class_label_indices: (batch_size, 1)
    # TODO: Implementiere spezifische, differenzierbare Constraint-Checks.
    # Dies ist hochgradig domänenspezifisch!
    # Beispiel: Wertebereiche für bestimmte numerische Features prüfen.
    # Beispiel: Abhängigkeiten zwischen aktivierten Kategorien (aus den Logits ableiten).
    # z.B. if protocol == GOOSE (höchste Prob.), dann muss gooseAppid != invalid_category_prob sein.
    
    # generated_cat_probs_list = [F.softmax(logits, dim=-1) for logits in generated_categorical_logits_list]
    # generated_cat_hard_samples = [torch.argmax(probs, dim=-1) for probs in generated_cat_probs_list]
    
    # Hier eine sehr simple Platzhalter-Strafe, wenn ein numerischer Wert außerhalb eines Bereichs liegt
    # (angenommen, das erste numerische Feature sollte zwischen 0.2 und 0.8 liegen)
    penalty = torch.tensor(0.0, device=generated_numerical.device)
    # if generated_numerical.size(1) > 0:
    #     out_of_bounds = (generated_numerical[:, 0] < 0.2) | (generated_numerical[:, 0] > 0.8)
    #     penalty = torch.mean(out_of_bounds.float()) * 1.0 # Strafe von 1.0 pro verletztem Sample
    
    return penalty # Durchschnittlicher Constraint-Verlust pro Sample (hier nur Platzhalter)


# --- Optimierer ---
opt_enc = optim.Adam(encoder.parameters(), lr=LR_VAE, betas=(BETA1, 0.999))
opt_gen_vae_part = optim.Adam(generator.parameters(), lr=LR_VAE, betas=(BETA1, 0.999)) # Für VAE-Updates von G
opt_gen_gan_part = optim.Adam(generator.parameters(), lr=LR_G, betas=(BETA1, 0.999)) # Für GAN-Updates von G
opt_disc = optim.Adam(discriminator.parameters(), lr=LR_D, betas=(BETA1, 0.999))


# --- Trainingsschleife ---
print("Starte Training...")
for epoch in range(EPOCHS):
    for i, (real_num_b, real_cat_idx_b, class_labels_idx_b) in enumerate(train_loader):
        real_num_batch = real_num_b.to(device)
        real_cat_indices_batch = real_cat_idx_b.to(device) if N_CATEGORICAL_FEATURES_ORIGINAL > 0 else None
        class_labels_indices_batch = class_labels_idx_b.to(device)

        batch_s = real_num_batch.size(0)
        
        real_labels_adv = torch.ones(batch_s, 1, device=device)
        fake_labels_adv = torch.zeros(batch_s, 1, device=device)

        # ----- VAE Training (Encoder + Generator/Decoder) -----
        encoder.train()
        generator.train() # Generator wird hier im VAE-Modus trainiert
        
        opt_enc.zero_grad()
        opt_gen_vae_part.zero_grad()

        mean, logvar = encoder(real_num_batch, real_cat_indices_batch, class_labels_indices_batch)
        generated_numerical_vae, generated_categorical_logits_vae = generator(
            z_noise_or_vae_sample=None, c_indices=class_labels_indices_batch, 
            use_vae_sampling=True, vae_mean=mean, vae_logvar=logvar
        )
        
        loss_recon, loss_kl = vae_loss_function(
            generated_numerical_vae, generated_categorical_logits_vae,
            real_num_batch, real_cat_indices_batch, mean, logvar
        )
        loss_constraint_vae = constraint_satisfaction_loss(
            generated_numerical_vae, generated_categorical_logits_vae, class_labels_indices_batch
        )
        total_vae_loss = W_RECON * loss_recon + W_KL * loss_kl + W_CONSTRAINT * loss_constraint_vae
        
        total_vae_loss.backward()
        opt_enc.step()
        opt_gen_vae_part.step() # Aktualisiert Generator-Gewichte basierend auf VAE-Verlust

        # ----- Diskriminator Training -----
        discriminator.train()
        generator.eval() # Generator wird für D-Training nicht trainiert, nur zum Sampeln verwendet

        opt_disc.zero_grad()

        # Echte Daten
        output_real = discriminator(real_num_batch, real_cat_indices_batch, class_labels_indices_batch, is_data_from_generator=False)
        loss_d_real = adversarial_loss_fn(output_real, real_labels_adv)

        # Falsche Daten
        noise = torch.randn(batch_s, LATENT_DIM, device=device)
        with torch.no_grad(): # Kein Gradient für G hier
            generated_numerical_gan, generated_categorical_logits_gan = generator(
                noise, class_labels_indices_batch, use_vae_sampling=False
            )
        
        output_fake = discriminator(
            generated_numerical_gan, # Kein detach nötig, da with torch.no_grad()
            generated_categorical_logits_gan, # Kein detach nötig
            class_labels_indices_batch,
            is_data_from_generator=True
        )
        loss_d_fake = adversarial_loss_fn(output_fake, fake_labels_adv)
        
        loss_d = (loss_d_real + loss_d_fake) / 2
        loss_d.backward()
        opt_disc.step()

        # ----- Generator Training (Adversarialer Teil) -----
        generator.train() # Generator wird jetzt im GAN-Modus trainiert
        discriminator.eval() # D wird hier nicht trainiert

        opt_gen_gan_part.zero_grad()
        
        noise = torch.randn(batch_s, LATENT_DIM, device=device) # Neuer Noise
        generated_numerical_gan_for_g, generated_categorical_logits_gan_for_g = generator(
            noise, class_labels_indices_batch, use_vae_sampling=False
        )
        output_g_fake = discriminator(
            generated_numerical_gan_for_g, generated_categorical_logits_gan_for_g, 
            class_labels_indices_batch, is_data_from_generator=True
        )
        loss_g_adv = adversarial_loss_fn(output_g_fake, real_labels_adv)
        loss_constraint_gan_for_g = constraint_satisfaction_loss(
             generated_numerical_gan_for_g, generated_categorical_logits_gan_for_g, class_labels_indices_batch
        )
        
        total_g_loss_gan = W_ADV * loss_g_adv + W_CONSTRAINT * loss_constraint_gan_for_g
        total_g_loss_gan.backward()
        opt_gen_gan_part.step() # Aktualisiert Generator-Gewichte basierend auf GAN-Verlust

        if i % 100 == 0: # Alle 100 Batches loggen
            print(f"[Epoch {epoch+1}/{EPOCHS}] [Batch {i+1}/{len(train_loader)}] "
                  f"L_D: {loss_d.item():.4f} | L_G_adv: {loss_g_adv.item():.4f} | "
                  f"L_VAE_recon: {loss_recon.item():.4f} | L_VAE_KL: {loss_kl.item():.4f} | "
                  f"L_C_VAE: {loss_constraint_vae.item():.4f} | L_C_GAN: {loss_constraint_gan_for_g.item():.4f}")

    # TODO: Validierungs-Loop und Modell-Checkpointing hier einfügen, wenn val_loader existiert
    # if val_loader:
    #     encoder.eval()
    #     generator.eval()
    #     discriminator.eval()
    #     # ... Validierungslogik ...


print("Training abgeschlossen.")
torch.save(generator.state_dict(), "generator_final.pth")
torch.save(discriminator.state_dict(), "discriminator_final.pth")
torch.save(encoder.state_dict(), "encoder_final.pth")