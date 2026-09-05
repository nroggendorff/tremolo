from diffusers import AutoencoderOobleck


def load_vae(config, dtype):
    if not config.vae_pretrained_repo:
        raise ValueError(
            "config.vae_pretrained_repo must point at a pretrained AutoencoderOobleck "
            "(a Hub repo id or a local directory)."
        )
    vae = AutoencoderOobleck.from_pretrained(
        config.vae_pretrained_repo,
        **(
            {"subfolder": config.vae_pretrained_subfolder}
            if config.vae_pretrained_subfolder
            else {}
        ),
    )
    vae.requires_grad_(False)
    vae.eval()

    if config.vae_slicing:
        vae.enable_slicing()

    if config.vae_tiling:
        vae.enable_tiling()

    return vae.to(dtype)
