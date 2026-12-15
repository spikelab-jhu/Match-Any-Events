from .tam import TAg
def build_temporal_phrase(config):
    if config['temporal_phase'] == True:
        return TAg(config['tag'])
    else:
        return None