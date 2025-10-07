from lib.models.DID import DID


def build_model(cfg, mean_size):
    if cfg['type'] == 'DID':
        return DID(mean_size=mean_size,backbone=cfg['backbone'],neck=cfg['neck'])
        # return DID(mean_size=mean_size)
    else:
        raise NotImplementedError("%s model is not supported" % cfg['type'])
