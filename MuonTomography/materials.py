from collections import namedtuple

# Define the structure for a material
Material = namedtuple('Material', ['name', 'radiation_length', 'density'])

# Material database (X0 in cm, density in g/cm^3)
MATERIALS = {
    'Air': Material('Air', 30516.0, 0.0012),
    'Water': Material('Water', 36.08, 1.00),
    'Plastic': Material('Plastic', 41.70, 1.05),
    'Aluminium': Material('Aluminium', 8.89, 2.70),
    'Concrete': Material('Concrete', 11.55, 2.30),
    'Iron': Material('Iron', 1.76, 7.87),
    'Copper': Material('Copper', 1.43, 8.96),
    'Lead': Material('Lead', 0.56, 11.34),
    'Tungsten': Material('Tungsten', 0.35, 19.30),
    'Uranium': Material('Uranium', 0.32, 18.95),
    
    # Polymers (Light materials with long radiation lengths)
    'Polyethylene': Material('Polyethylene', 47.20, 0.94),
    'Polystyrene': Material('Polystyrene', 42.70, 1.05),
    'Plexiglass': Material('Plexiglass', 34.20, 1.19),
    'Polycarbonate': Material('Polycarbonate', 34.20, 1.20)
}
