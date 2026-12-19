

def bilinear_interpolation(neighbors, t, t_prime):
    """
        neighbors : 2x2 pixels
        t : percentage a long the horizontal axis
        t_prime : percentage along the vertical axis
    """
    f1 = (1-t) * neighbors[0, 0] + t * neighbors[0, 1]
    f2 = (1-t) * neighbors[1, 0] + t * neighbors[1, 1]

    f3 = (1-t_prime) * f1 + t_prime * f2

    return f3

