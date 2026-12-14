from src.model.contracts import FrequencyBand, MaterialType

MATERIAL_ATTENUATION = {
    FrequencyBand.GHZ_2_4: {
        MaterialType.AIR: 0.0,
        MaterialType.GLASS: 3.0,
        MaterialType.BRICK: 6.0,
        MaterialType.CONCRETE: 12.0,
    },
    FrequencyBand.GHZ_5: {
        MaterialType.AIR: 0.0,
        MaterialType.GLASS: 5.0,
        MaterialType.BRICK: 10.0,
        MaterialType.CONCRETE: 18.0,
    },
}


def get_attenuation_db(material: MaterialType | int, band: FrequencyBand | int) -> float:
    if isinstance(material, bool) or isinstance(band, bool):
        raise ValueError("Nieprawidłowy typ materiału lub pasma.")
    mat = MaterialType(int(material))
    freq = FrequencyBand(int(band))
    return MATERIAL_ATTENUATION[freq][mat]


def is_transmitter_allowed(material: MaterialType | int) -> bool:
    if isinstance(material, bool):
        return False
    return MaterialType(int(material)) == MaterialType.AIR