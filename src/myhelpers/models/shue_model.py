"""Returns the rotation matrix for local vectors on the Magnetopause."""

import numpy as np
import numpy.typing as npt


def shue_boundary_basis(
    theta: float | npt.NDArray,
    phi: float | npt.NDArray,
    alpha: float | npt.NDArray,
) -> np.ndarray:
    """Return the Shue boundary basis in Cartesian coordinates.

    Args:
    ----------
    theta : float
        Angle from the +X subsolar direction [rad].
    phi : float
        Azimuth measured from +Y toward +Z [rad].
    alpha : float
        Shue model flaring parameter.

    Returns:
    -------
    np.ndarray
        3x3 transformation matrix with columns
        (normal, meridional tangent, azimuthal tangent).
    """
    q = alpha * np.tan(theta * 2)
    norm = np.sqrt(1 + q**2)

    e_r = np.array(
        [
            np.cos(theta),
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
        ]
    )

    e_theta = np.array(
        [
            -np.sin(theta),
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
        ]
    )

    e_phi = np.array(
        [
            0,
            -np.sin(phi),
            np.cos(phi),
        ]
    )

    normal = (e_r - q * e_theta) / norm
    tangent_1 = (q * e_r + e_theta) / norm
    tangent_2 = e_phi

    return np.column_stack((normal, tangent_1, tangent_2))


def cartesian_to_shue_angles(
    x: float | npt.NDArray, y: float | npt.NDArray, z: float | npt.NDArray
):
    """Return the spherical coordinates as defined for the shue_boundary_basis function.

    Theta is defined from the x-axis, r is the total vector length, and phi is defined as the angle from the y axis to the z axis.

    Args:
        x: input coordinate in cartesian space
        y: input coordinate in cartesian space
        z: input coordinate in cartesian space

    Returns:
        r, theta, phi. r has same units as input coordinates and theta, phi are given in rad.
    """
    r = np.sqrt(x**2 + y**2 + z**2)

    theta = np.arctan2(np.sqrt(y**2 + z**2), x)
    phi = np.arctan2(z, y)

    return r, theta, phi
